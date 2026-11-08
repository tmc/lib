package main

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"sort"
	"strings"
	"sync"
	"text/tabwriter"
	"time"
)

func init() {
	registerSubcommand("disagg", runDisaggCmd)
}

const (
	fnv64OffsetBasis uint64 = 14695981039346656037
	fnv64Prime       uint64 = 1099511628211

	// DisaggEnvelopeHeaderBytes accounts for fixed wire framing metadata
	// (request ID header, token ID, tap indices, checksum, and dimensions).
	DisaggEnvelopeHeaderBytes = 64
)

// LayerKVTransferSlice holds the wire-transferred KV cache state for a single
// transformer layer during prefill-to-decode disaggregation handoff.
//
// For AttnSliding layers, only the active circular ring window
// (min(PromptLen, WindowSize) rows) is transferred in compact BF16 alongside
// physical slot indices and logical position tags, pruning all expired prompt
// rows outside the sliding window.
//
// For AttnFull layers, all PromptLen KV rows are quantized into block-32 OCP
// MXFP8 (FP8 E4M3 data + UE8M0 shared power-of-two block scales) before
// crossing the NVLink or RDMA fabric.
type LayerKVTransferSlice struct {
	LayerIndex      int           `json:"layer_index"`
	AttnKind        AttentionKind `json:"attn_kind"`
	PromptLen       int           `json:"prompt_len"`
	WindowSize      int           `json:"window_size,omitempty"`
	TransferredRows int           `json:"transferred_rows"`
	NumKVHeads      int           `json:"num_kv_heads"`
	HeadDim         int           `json:"head_dim"`
	DType           DType         `json:"dtype"`

	// AttnSliding wire payload: active circular ring window slots (len == TransferredRows).
	RingSlots   []int    `json:"ring_slots,omitempty"`
	SlotPosTags []int    `json:"slot_pos_tags,omitempty"`
	RingKBF16   []uint16 `json:"-"`
	RingVBF16   []uint16 `json:"-"`

	// AttnFull wire payload: block-32 OCP MXFP8 (E4M3 data + E8M0 scale bytes).
	FullKData   []uint8 `json:"-"`
	FullKScales []uint8 `json:"-"`
	FullVData   []uint8 `json:"-"`
	FullVScales []uint8 `json:"-"`

	RawBF16Bytes     int64 `json:"raw_bf16_bytes"`
	TransferredBytes int64 `json:"transferred_bytes"`
}

// DisaggKVPayloads is the self-contained prefill-to-decode handoff envelope
// streamed from a PrefillWorker to a DecodeWorker over NVLink or RDMA.
//
// In addition to pruned sliding-ring slices and MXFP8-compressed full-attention
// KV slices, it carries the first generated token (t_0) and the 3 pre-final-norm
// hidden-state tap vectors ([N-3, N-2, N-1]) for prompt token L-1 so the
// DecodeWorker can immediately launch its first K-token speculative draft and
// verification step with zero prefill recomputation.
type DisaggKVPayloads struct {
	RequestID          string                 `json:"request_id"`
	PromptLen          int                    `json:"prompt_len"`
	SlidingWindow      int                    `json:"sliding_window"`
	NumLayers          int                    `json:"num_layers"`
	NumSlidingLayers   int                    `json:"num_sliding_layers"`
	NumFullLayers      int                    `json:"num_full_layers"`
	NumAttentionHeads  int                    `json:"num_attention_heads"`
	NumKeyValueHeads   int                    `json:"num_key_value_heads"`
	HeadDim            int                    `json:"head_dim"`
	HiddenSize         int                    `json:"hidden_size"`
	VocabSize          int                    `json:"vocab_size"`
	FirstToken         int32                  `json:"first_token"`
	TapLayers          [3]int                 `json:"tap_layers"`
	TapVectorsBF16     []uint16               `json:"-"` // [3 * HiddenSize] pre-final-norm tap vectors for token L-1
	Layers             []LayerKVTransferSlice `json:"layers"`
	RawBF16KVBytes     int64                  `json:"raw_bf16_kv_bytes"`
	TransferredKVBytes int64                  `json:"transferred_kv_bytes"`
	TapTransferBytes   int64                  `json:"tap_transfer_bytes"`
	TransferredBytes   int64                  `json:"transferred_bytes"`
	SavingsBytes       int64                  `json:"savings_bytes"`
	SavingsRatio       float64                `json:"savings_ratio"`
	CompressionFactor  float64                `json:"compression_factor"`
	ChecksumFNV64      uint64                 `json:"checksum_fnv64"`
}

// fnvHashUint64 folds a 64-bit word into an FNV-1a 64-bit state in little-endian byte order.
func fnvHashUint64(h, v uint64) uint64 {
	for shift := 0; shift < 64; shift += 8 {
		h ^= (v >> uint(shift)) & 0xFF
		h *= fnv64Prime
	}
	return h
}

// fnvHashUint16Slice folds a uint16 slice into an FNV-1a 64-bit state.
func fnvHashUint16Slice(h uint64, s []uint16) uint64 {
	for _, v := range s {
		h ^= uint64(v & 0xFF)
		h *= fnv64Prime
		h ^= uint64((v >> 8) & 0xFF)
		h *= fnv64Prime
	}
	return h
}

// fnvHashUint8Slice folds a byte slice into an FNV-1a 64-bit state.
func fnvHashUint8Slice(h uint64, s []uint8) uint64 {
	for _, b := range s {
		h ^= uint64(b)
		h *= fnv64Prime
	}
	return h
}

// ComputeChecksum calculates the 64-bit FNV-1a integrity digest over the
// envelope metadata, 3-layer tap vectors, and all per-layer KV transfer slices.
func (p *DisaggKVPayloads) ComputeChecksum() uint64 {
	if p == nil {
		return 0
	}
	h := fnv64OffsetBasis
	h = fnvHashUint8Slice(h, []uint8(p.RequestID))
	h = fnvHashUint64(h, uint64(p.PromptLen))
	h = fnvHashUint64(h, uint64(p.SlidingWindow))
	h = fnvHashUint64(h, uint64(p.NumLayers))
	h = fnvHashUint64(h, uint64(p.NumAttentionHeads))
	h = fnvHashUint64(h, uint64(p.NumKeyValueHeads))
	h = fnvHashUint64(h, uint64(p.HeadDim))
	h = fnvHashUint64(h, uint64(p.HiddenSize))
	h = fnvHashUint64(h, uint64(p.VocabSize))
	h = fnvHashUint64(h, uint64(uint32(p.FirstToken)))
	for _, tl := range p.TapLayers {
		h = fnvHashUint64(h, uint64(tl))
	}
	h = fnvHashUint16Slice(h, p.TapVectorsBF16)

	for _, layer := range p.Layers {
		h = fnvHashUint64(h, uint64(layer.LayerIndex))
		h = fnvHashUint8Slice(h, []uint8(layer.AttnKind))
		h = fnvHashUint64(h, uint64(layer.PromptLen))
		h = fnvHashUint64(h, uint64(layer.WindowSize))
		h = fnvHashUint64(h, uint64(layer.TransferredRows))
		h = fnvHashUint64(h, uint64(layer.NumKVHeads))
		h = fnvHashUint64(h, uint64(layer.HeadDim))
		for _, slot := range layer.RingSlots {
			h = fnvHashUint64(h, uint64(slot))
		}
		for _, tag := range layer.SlotPosTags {
			h = fnvHashUint64(h, uint64(tag))
		}
		h = fnvHashUint16Slice(h, layer.RingKBF16)
		h = fnvHashUint16Slice(h, layer.RingVBF16)
		h = fnvHashUint8Slice(h, layer.FullKData)
		h = fnvHashUint8Slice(h, layer.FullKScales)
		h = fnvHashUint8Slice(h, layer.FullVData)
		h = fnvHashUint8Slice(h, layer.FullVScales)
	}
	return h
}

// VerifyChecksum checks structural slice bounds and verifies that the payload's
// 64-bit FNV-1a checksum matches its contents.
func (p *DisaggKVPayloads) VerifyChecksum() error {
	if p == nil {
		return errors.New("disagg handoff: nil payload")
	}
	if p.PromptLen <= 0 {
		return fmt.Errorf("disagg handoff: invalid prompt_len %d", p.PromptLen)
	}
	if p.NumLayers <= 0 || len(p.Layers) != p.NumLayers {
		return fmt.Errorf("disagg handoff: layer count %d != num_layers %d", len(p.Layers), p.NumLayers)
	}
	if p.HiddenSize <= 0 || len(p.TapVectorsBF16) != 3*p.HiddenSize {
		return fmt.Errorf("disagg handoff: tap vector length %d != 3*hidden_size %d", len(p.TapVectorsBF16), 3*p.HiddenSize)
	}
	got := p.ComputeChecksum()
	if got != p.ChecksumFNV64 {
		return fmt.Errorf("disagg handoff: checksum mismatch (got 0x%016x, want 0x%016x)", got, p.ChecksumFNV64)
	}
	return nil
}

// PackDisaggHandoff constructs a compact prefill-to-decode KV and tap handoff
// envelope from a completed prefill controller state:
//   - AttnSliding layers are pruned to their active circular ring window
//     (min(PromptLen, SlidingWindow) rows) and packed in BF16.
//   - AttnFull layers have all PromptLen KV rows quantized into block-32 OCP
//     MXFP8 (FP8 E4M3 data + E8M0 shared scales).
//   - The first generated token (firstToken) and 3 pre-final-norm hidden-state
//     tap vectors ([N-3, N-2, N-1]) for token L-1 are attached alongside a
//     64-bit FNV-1a integrity checksum and wire-transfer byte savings report.
func PackDisaggHandoff(
	requestID string,
	topo *Topology,
	ctrl *WholeStepSpecController,
	firstToken int32,
) (*DisaggKVPayloads, error) {
	if topo == nil {
		return nil, errors.New("pack disagg handoff: nil topology")
	}
	if ctrl == nil {
		return nil, errors.New("pack disagg handoff: nil spec controller")
	}
	if len(topo.Layers) == 0 {
		topo.PopulateLayers()
	}
	if err := topo.Validate(); err != nil {
		return nil, fmt.Errorf("pack disagg handoff validate topology: %w", err)
	}
	promptLen := ctrl.CommittedPos
	if promptLen <= 0 {
		return nil, fmt.Errorf("pack disagg handoff: controller CommittedPos (%d) must be > 0", promptLen)
	}
	if int(firstToken) < 0 || int(firstToken) >= topo.VocabSize {
		return nil, fmt.Errorf("pack disagg handoff: firstToken %d out of range [0, %d)", firstToken, topo.VocabSize)
	}

	kvStride := topo.NumKeyValueHeads * topo.HeadDim
	if kvStride <= 0 || kvStride%32 != 0 {
		return nil, fmt.Errorf("pack disagg handoff: kvStride (%d) must be a positive multiple of 32 for MXFP8 transfer", kvStride)
	}

	tapRow, err := ctrl.Tap.SelectRow(0)
	if err != nil {
		return nil, fmt.Errorf("pack disagg handoff select tap row: %w", err)
	}
	var tapLayers [3]int
	if len(ctrl.Tap.TapLayers) >= 3 {
		tapLayers = [3]int{ctrl.Tap.TapLayers[0], ctrl.Tap.TapLayers[1], ctrl.Tap.TapLayers[2]}
	} else {
		tapLayers = topo.DefaultTapLayers()
	}

	tapBF16 := make([]uint16, 3*topo.HiddenSize)
	for i := 0; i < len(tapBF16) && i < len(tapRow); i++ {
		tapBF16[i] = EncodeBF16(tapRow[i])
	}

	layerSlices := make([]LayerKVTransferSlice, len(topo.Layers))
	var (
		ringIdx            int
		fullIdx            int
		rawBF16KVBytes     int64
		transferredKVBytes int64
		numSliding         int
		numFull            int
	)

	for i, lSpec := range topo.Layers {
		layerRawBytes := int64(promptLen) * int64(kvStride) * 2 * 2 // K + V in BF16 (2B/elem)
		rawBF16KVBytes += layerRawBytes

		if lSpec.Attn == AttnSliding {
			if ringIdx >= len(ctrl.RingLayers) {
				return nil, fmt.Errorf("pack disagg handoff: sliding layer %d exceeds RingLayers count %d", i, len(ctrl.RingLayers))
			}
			ring := ctrl.RingLayers[ringIdx]
			ringIdx++
			numSliding++

			activeRows := promptLen
			if ring.WindowSize < activeRows {
				activeRows = ring.WindowSize
			}
			startPos := promptLen - activeRows

			slots := make([]int, activeRows)
			posTags := make([]int, activeRows)
			kBF16 := make([]uint16, activeRows*kvStride)
			vBF16 := make([]uint16, activeRows*kvStride)

			for r := 0; r < activeRows; r++ {
				logicalPos := startPos + r
				physSlot := logicalPos % ring.WindowSize
				posTag, kVec, vVec, err := ring.ReadSlot(physSlot)
				if err != nil {
					return nil, fmt.Errorf("pack disagg handoff layer %d slot %d: %w", i, physSlot, err)
				}
				slots[r] = physSlot
				posTags[r] = posTag
				dstBase := r * kvStride
				for d := 0; d < kvStride; d++ {
					kBF16[dstBase+d] = EncodeBF16(kVec[d])
					vBF16[dstBase+d] = EncodeBF16(vVec[d])
				}
			}

			sliceBytes := int64(len(kBF16)+len(vBF16)) * 2
			transferredKVBytes += sliceBytes

			layerSlices[i] = LayerKVTransferSlice{
				LayerIndex:       i,
				AttnKind:         AttnSliding,
				PromptLen:        promptLen,
				WindowSize:       ring.WindowSize,
				TransferredRows:  activeRows,
				NumKVHeads:       topo.NumKeyValueHeads,
				HeadDim:          topo.HeadDim,
				DType:            DTypeBF16,
				RingSlots:        slots,
				SlotPosTags:      posTags,
				RingKBF16:        kBF16,
				RingVBF16:        vBF16,
				RawBF16Bytes:     layerRawBytes,
				TransferredBytes: sliceBytes,
			}
		} else {
			if fullIdx >= len(ctrl.FullLayers) {
				return nil, fmt.Errorf("pack disagg handoff: full layer %d exceeds FullLayers count %d", i, len(ctrl.FullLayers))
			}
			full := ctrl.FullLayers[fullIdx]
			fullIdx++
			numFull++

			totalElems := promptLen * kvStride
			if full.CommittedLen < promptLen || len(full.K) < totalElems || len(full.V) < totalElems {
				return nil, fmt.Errorf("pack disagg handoff: full layer %d CommittedLen=%d < promptLen=%d", i, full.CommittedLen, promptLen)
			}

			kData, kScales, err := QuantizeBlock32MXFP8(full.K[:totalElems])
			if err != nil {
				return nil, fmt.Errorf("pack disagg handoff layer %d quantize K: %w", i, err)
			}
			vData, vScales, err := QuantizeBlock32MXFP8(full.V[:totalElems])
			if err != nil {
				return nil, fmt.Errorf("pack disagg handoff layer %d quantize V: %w", i, err)
			}

			sliceBytes := int64(len(kData) + len(kScales) + len(vData) + len(vScales))
			transferredKVBytes += sliceBytes

			layerSlices[i] = LayerKVTransferSlice{
				LayerIndex:       i,
				AttnKind:         AttnFull,
				PromptLen:        promptLen,
				TransferredRows:  promptLen,
				NumKVHeads:       topo.NumKeyValueHeads,
				HeadDim:          topo.HeadDim,
				DType:            DTypeMXFP8,
				FullKData:        kData,
				FullKScales:      kScales,
				FullVData:        vData,
				FullVScales:      vScales,
				RawBF16Bytes:     layerRawBytes,
				TransferredBytes: sliceBytes,
			}
		}
	}

	tapBytes := int64(len(tapBF16)) * 2
	totalTransferred := transferredKVBytes + tapBytes + DisaggEnvelopeHeaderBytes
	savingsBytes := rawBF16KVBytes - totalTransferred
	var savingsRatio, compressionFactor float64
	if rawBF16KVBytes > 0 {
		savingsRatio = float64(savingsBytes) / float64(rawBF16KVBytes)
	}
	if totalTransferred > 0 {
		compressionFactor = float64(rawBF16KVBytes) / float64(totalTransferred)
	}

	payload := &DisaggKVPayloads{
		RequestID:          requestID,
		PromptLen:          promptLen,
		SlidingWindow:      topo.SlidingWindow,
		NumLayers:          len(topo.Layers),
		NumSlidingLayers:   numSliding,
		NumFullLayers:      numFull,
		NumAttentionHeads:  topo.NumAttentionHeads,
		NumKeyValueHeads:   topo.NumKeyValueHeads,
		HeadDim:            topo.HeadDim,
		HiddenSize:         topo.HiddenSize,
		VocabSize:          topo.VocabSize,
		FirstToken:         firstToken,
		TapLayers:          tapLayers,
		TapVectorsBF16:     tapBF16,
		Layers:             layerSlices,
		RawBF16KVBytes:     rawBF16KVBytes,
		TransferredKVBytes: transferredKVBytes,
		TapTransferBytes:   tapBytes,
		TransferredBytes:   totalTransferred,
		SavingsBytes:       savingsBytes,
		SavingsRatio:       savingsRatio,
		CompressionFactor:  compressionFactor,
	}
	payload.ChecksumFNV64 = payload.ComputeChecksum()
	return payload, nil
}

// UnpackDisaggHandoff verifies the 64-bit FNV-1a integrity checksum on a wire
// handoff payload and reconstructs a DecodeWorker's WholeStepSpecController
// (`SlidingRingKV`, `FullVerifyKV`, and `TapCollector` row 0) plus the first
// generated token (t_0) and 3-layer tap vector so speculative decoding can
// begin immediately with zero prefill recomputation.
func UnpackDisaggHandoff(
	payload *DisaggKVPayloads,
	topo *Topology,
	draftK int,
	maxNewTokens int,
) (*WholeStepSpecController, int32, []float32, error) {
	if err := payload.VerifyChecksum(); err != nil {
		return nil, 0, nil, err
	}
	if topo == nil {
		return nil, 0, nil, errors.New("unpack disagg handoff: nil topology")
	}
	if len(topo.Layers) == 0 {
		topo.PopulateLayers()
	}
	if len(topo.Layers) != payload.NumLayers {
		return nil, 0, nil, fmt.Errorf("unpack disagg handoff: topology layers %d != payload layers %d", len(topo.Layers), payload.NumLayers)
	}
	if draftK <= 0 {
		if topo.Draft != nil && topo.Draft.NumDraftTokens > 0 {
			draftK = topo.Draft.NumDraftTokens
		} else {
			draftK = 3
		}
	}
	if maxNewTokens <= 0 {
		maxNewTokens = 16
	}

	maxSeqNeeded := payload.PromptLen + maxNewTokens + draftK + 32
	if topo.MaxSeqLen > maxSeqNeeded {
		maxSeqNeeded = topo.MaxSeqLen
	}
	winSize := payload.SlidingWindow
	if winSize <= 0 {
		winSize = topo.SlidingWindow
	}
	if winSize <= 0 {
		winSize = 512
	}

	ctrl, err := NewWholeStepSpecControllerFromTopology(topo, draftK, winSize, maxSeqNeeded)
	if err != nil {
		return nil, 0, nil, fmt.Errorf("unpack disagg handoff init controller: %w", err)
	}

	kvStride := topo.NumKeyValueHeads * topo.HeadDim
	var ringIdx, fullIdx int

	for i, slice := range payload.Layers {
		if slice.LayerIndex != i {
			return nil, 0, nil, fmt.Errorf("unpack disagg handoff: layer index mismatch at %d (got %d)", i, slice.LayerIndex)
		}
		if slice.NumKVHeads != topo.NumKeyValueHeads || slice.HeadDim != topo.HeadDim {
			return nil, 0, nil, fmt.Errorf("unpack disagg handoff: layer %d KV geometry [%d, %d] != [%d, %d]",
				i, slice.NumKVHeads, slice.HeadDim, topo.NumKeyValueHeads, topo.HeadDim)
		}

		if slice.AttnKind == AttnSliding {
			if ringIdx >= len(ctrl.RingLayers) {
				return nil, 0, nil, fmt.Errorf("unpack disagg handoff: sliding layer %d exceeds controller RingLayers", i)
			}
			ring := ctrl.RingLayers[ringIdx]
			ringIdx++

			wantActive := payload.PromptLen
			if ring.WindowSize < wantActive {
				wantActive = ring.WindowSize
			}
			if slice.TransferredRows != wantActive {
				return nil, 0, nil, fmt.Errorf("unpack disagg handoff: sliding layer %d transferred_rows %d != expected %d",
					i, slice.TransferredRows, wantActive)
			}
			if len(slice.RingSlots) != wantActive || len(slice.SlotPosTags) != wantActive {
				return nil, 0, nil, fmt.Errorf("unpack disagg handoff: sliding layer %d slot metadata length mismatch", i)
			}
			if len(slice.RingKBF16) != wantActive*kvStride || len(slice.RingVBF16) != wantActive*kvStride {
				return nil, 0, nil, fmt.Errorf("unpack disagg handoff: sliding layer %d KV BF16 slice length mismatch", i)
			}

			for r := 0; r < wantActive; r++ {
				physSlot := slice.RingSlots[r]
				if physSlot < 0 || physSlot >= ring.WindowSize {
					return nil, 0, nil, fmt.Errorf("unpack disagg handoff: sliding layer %d invalid physSlot %d", i, physSlot)
				}
				srcOff := r * kvStride
				dstOff := physSlot * kvStride
				for d := 0; d < kvStride; d++ {
					ring.K[dstOff+d] = DecodeBF16(slice.RingKBF16[srcOff+d])
					ring.V[dstOff+d] = DecodeBF16(slice.RingVBF16[srcOff+d])
				}
				ring.SlotPosTag[physSlot] = slice.SlotPosTags[r]
			}
			ring.CommittedPos = payload.PromptLen
		} else if slice.AttnKind == AttnFull {
			if fullIdx >= len(ctrl.FullLayers) {
				return nil, 0, nil, fmt.Errorf("unpack disagg handoff: full layer %d exceeds controller FullLayers", i)
			}
			full := ctrl.FullLayers[fullIdx]
			fullIdx++

			if slice.TransferredRows != payload.PromptLen {
				return nil, 0, nil, fmt.Errorf("unpack disagg handoff: full layer %d transferred_rows %d != prompt_len %d",
					i, slice.TransferredRows, payload.PromptLen)
			}
			totalElems := payload.PromptLen * kvStride
			kF32, err := DequantizeMXFP8(slice.FullKData, slice.FullKScales)
			if err != nil {
				return nil, 0, nil, fmt.Errorf("unpack disagg handoff layer %d dequantize K: %w", i, err)
			}
			vF32, err := DequantizeMXFP8(slice.FullVData, slice.FullVScales)
			if err != nil {
				return nil, 0, nil, fmt.Errorf("unpack disagg handoff layer %d dequantize V: %w", i, err)
			}
			if len(kF32) != totalElems || len(vF32) != totalElems {
				return nil, 0, nil, fmt.Errorf("unpack disagg handoff layer %d dequantized length %d != %d", i, len(kF32), totalElems)
			}
			copy(full.K[:totalElems], kF32)
			copy(full.V[:totalElems], vF32)
			full.CommittedLen = payload.PromptLen
			full.SpecLen = 0
		} else {
			return nil, 0, nil, fmt.Errorf("unpack disagg handoff: unknown attention kind %q at layer %d", slice.AttnKind, i)
		}
	}

	ctrl.CommittedPos = payload.PromptLen

	tapVec := make([]float32, 3*topo.HiddenSize)
	for i, u := range payload.TapVectorsBF16 {
		tapVec[i] = DecodeBF16(u)
	}
	for tIdx, layerIdx := range ctrl.Tap.TapLayers {
		if tIdx >= 3 {
			break
		}
		layerHidden := tapVec[tIdx*topo.HiddenSize : (tIdx+1)*topo.HiddenSize]
		if _, err := ctrl.Tap.CaptureLayer(layerIdx, 1, layerHidden); err != nil {
			return nil, 0, nil, fmt.Errorf("unpack disagg handoff restore tap layer %d: %w", layerIdx, err)
		}
	}

	return ctrl, payload.FirstToken, tapVec, nil
}

// canonicalizeMXFP8InPlace quantizes and dequantizes dst in-place using block-32
// OCP MXFP8 so prefill and decode full-attention KV caches share the exact same
// hardware block-scaled numerical representation as the NVLink/RDMA wire format.
func canonicalizeMXFP8InPlace(dst []float32) error {
	data, scales, err := QuantizeBlock32MXFP8(dst)
	if err != nil {
		return err
	}
	deq, err := DequantizeMXFP8(data, scales)
	if err != nil {
		return err
	}
	copy(dst, deq)
	return nil
}

// canonicalizeBF16InPlace rounds dst in-place to BF16 precision.
func canonicalizeBF16InPlace(dst []float32) {
	for i, v := range dst {
		dst[i] = DecodeBF16(EncodeBF16(v))
	}
}

// synthLayerKV generates deterministic K and V projections `[kvStride]` for a
// token `tok` at logical position `pos` in layer `layerIdx`.
func synthLayerKV(tok int32, pos, layerIdx, kvStride int, attnKind AttentionKind, kOut, vOut []float32) error {
	seed := uint32(int(tok)*131 + pos*17 + layerIdx*31 + 7)
	for i := 0; i < kvStride; i++ {
		s1 := seed + uint32(i*19)
		s2 := seed ^ uint32(i*29+11)
		kVal := float32(int(s1%181)-90) * 0.005
		vVal := float32(int(s2%173)-86) * 0.005
		kOut[i] = kVal
		vOut[i] = vVal
	}
	if attnKind == AttnFull {
		if err := canonicalizeMXFP8InPlace(kOut); err != nil {
			return err
		}
		if err := canonicalizeMXFP8InPlace(vOut); err != nil {
			return err
		}
	} else {
		canonicalizeBF16InPlace(kOut)
		canonicalizeBF16InPlace(vOut)
	}
	return nil
}

// synthQueryVec generates a deterministic query vector `[numQHeads * headDim]`
// for `tok` at `pos` in `layerIdx`.
func synthQueryVec(tok int32, pos, layerIdx, qStride int, qOut []float32) {
	seed := uint32(int(tok)*97 + pos*23 + layerIdx*13 + 3)
	for i := 0; i < qStride; i++ {
		s := seed + uint32(i*11)
		qOut[i] = float32(int(s%157)-78) * 0.006
	}
	canonicalizeBF16InPlace(qOut)
}

// synthTapHidden computes a deterministic pre-final-norm hidden vector `[hiddenSize]`
// at `layerIdx` for `tok` at `pos`, conditioned on `attnSummary`, and canonicalizes to BF16.
func synthTapHidden(tok int32, pos, layerIdx, hiddenSize int, attnSummary float32, out []float32) {
	base := float32(int((uint32(tok)*43+uint32(pos*19+layerIdx*7))%127)-63) * 0.008
	summaryTerm := DecodeBF16(EncodeBF16(attnSummary)) * 0.125
	for d := 0; d < hiddenSize; d++ {
		wave := float32(int((d*17+layerIdx*11+pos*5)%101)-50) * 0.004
		out[d] = DecodeBF16(EncodeBF16(base + wave + summaryTerm))
	}
}

// selectFirstTokenFromTap deterministically computes the first generated token t_0
// at the end of prefill from the 3-layer tap vector and last prompt token.
func selectFirstTokenFromTap(tapVec []float32, lastPromptTok int32, vocabSize int) int32 {
	if vocabSize <= 0 {
		vocabSize = 4096
	}
	h := uint64(14695981039346656037)
	h = fnvHashUint64(h, uint64(uint32(lastPromptTok)))
	for i := 0; i < len(tapVec); i += 4 {
		u := EncodeBF16(tapVec[i])
		h ^= uint64(u)
		h *= fnv64Prime
	}
	tok := int32(h % uint64(vocabSize))
	if tok <= 0 {
		tok = 1
	}
	return tok
}

// executePrefillPass populates `ctrl`'s hybrid KV caches (`SlidingRingKV` and
// `FullVerifyKV`) across all `promptTokens`, captures the 3-layer pre-final-norm
// tap state at token L-1, and returns `(firstToken, tapVec, err)`.
func executePrefillPass(topo *Topology, ctrl *WholeStepSpecController, promptTokens []int32) (int32, []float32, error) {
	if len(promptTokens) == 0 {
		return 0, nil, errors.New("prefill pass: empty promptTokens")
	}
	if len(topo.Layers) == 0 {
		topo.PopulateLayers()
	}

	kvStride := topo.NumKeyValueHeads * topo.HeadDim
	qStride := topo.NumAttentionHeads * topo.HeadDim
	scale := float32(1.0 / math.Sqrt(float64(topo.HeadDim)))

	kBuf := make([]float32, kvStride)
	vBuf := make([]float32, kvStride)
	qBuf := make([]float32, qStride)

	tapSet := make(map[int]bool, len(ctrl.Tap.TapLayers))
	for _, tl := range ctrl.Tap.TapLayers {
		tapSet[tl] = true
	}

	// Write all prompt positions [0 .. L-1] into SlidingRingKV and FullVerifyKV.
	var ringIdx, fullIdx int
	for lIdx, lSpec := range topo.Layers {
		if lSpec.Attn == AttnSliding {
			ring := ctrl.RingLayers[ringIdx]
			ringIdx++
			for pos, tok := range promptTokens {
				if err := synthLayerKV(tok, pos, lIdx, kvStride, AttnSliding, kBuf, vBuf); err != nil {
					return 0, nil, err
				}
				if err := ring.WriteToken(pos, kBuf, vBuf); err != nil {
					return 0, nil, err
				}
			}
		} else {
			full := ctrl.FullLayers[fullIdx]
			fullIdx++
			for pos, tok := range promptTokens {
				if err := synthLayerKV(tok, pos, lIdx, kvStride, AttnFull, kBuf, vBuf); err != nil {
					return 0, nil, err
				}
				if err := full.WriteCommittedToken(pos, kBuf, vBuf); err != nil {
					return 0, nil, err
				}
			}
		}
	}

	lastPos := len(promptTokens) - 1
	lastTok := promptTokens[lastPos]
	ctrl.CommittedPos = len(promptTokens)

	// Evaluate attention at the final prompt position L-1 for tap layers [N-3, N-2, N-1]
	// and capture the 3 pre-final-norm hidden-state tap vectors into row 0.
	ringIdx = 0
	fullIdx = 0
	hiddenBuf := make([]float32, topo.HiddenSize)
	for lIdx, lSpec := range topo.Layers {
		isTap := tapSet[lIdx]
		var attnOut []float32
		var err error
		if lSpec.Attn == AttnSliding {
			ring := ctrl.RingLayers[ringIdx]
			ringIdx++
			if isTap {
				synthQueryVec(lastTok, lastPos, lIdx, qStride, qBuf)
				attnOut, err = ring.AttendTiledOnlineSoftmax(qBuf, lastPos, scale)
				if err != nil {
					return 0, nil, err
				}
			}
		} else {
			full := ctrl.FullLayers[fullIdx]
			fullIdx++
			if isTap {
				synthQueryVec(lastTok, lastPos, lIdx, qStride, qBuf)
				attnOut, err = full.AttendVerifyMQA(qBuf, lastPos, 1, nil, scale)
				if err != nil {
					return 0, nil, err
				}
			}
		}
		if isTap {
			var summary float32
			for _, v := range attnOut {
				summary += v
			}
			synthTapHidden(lastTok, lastPos, lIdx, topo.HiddenSize, summary, hiddenBuf)
			if _, err := ctrl.Tap.CaptureLayer(lIdx, 1, hiddenBuf); err != nil {
				return 0, nil, err
			}
		}
	}

	tapVec, err := ctrl.Tap.SelectRow(0)
	if err != nil {
		return 0, nil, err
	}
	firstTok := selectFirstTokenFromTap(tapVec, lastTok, topo.VocabSize)
	return firstTok, tapVec, nil
}

// executeSpecDecodeLoop runs K-token speculative drafting and M = K+1 parallel
// target verification steps starting from `(ctrl, firstToken, tapVec)` until
// `maxNewTokens` tokens have been generated.
func executeSpecDecodeLoop(
	topo *Topology,
	ctrl *WholeStepSpecController,
	firstToken int32,
	initialTapVec []float32,
	maxNewTokens int,
) (generated []int32, steps int, totalAccepted int, totalProposed int, err error) {
	if maxNewTokens <= 0 {
		maxNewTokens = 16
	}
	generated = make([]int32, 0, maxNewTokens)
	generated = append(generated, firstToken)
	if len(generated) >= maxNewTokens {
		return generated, 0, 0, 0, nil
	}

	draftTokens, _, err := ctrl.Drafter.DraftTokens(initialTapVec, firstToken, false)
	if err != nil {
		return nil, 0, 0, 0, fmt.Errorf("initial draft tokens: %w", err)
	}

	kvStride := topo.NumKeyValueHeads * topo.HeadDim
	qStride := topo.NumAttentionHeads * topo.HeadDim
	numVerify := ctrl.DraftK + 1
	scale := float32(1.0 / math.Sqrt(float64(topo.HeadDim)))

	tapSet := make(map[int]bool, len(ctrl.Tap.TapLayers))
	for _, tl := range ctrl.Tap.TapLayers {
		tapSet[tl] = true
	}

	kStep := make([]float32, kvStride)
	vStep := make([]float32, kvStride)
	qSingle := make([]float32, qStride)
	specFullK := make([]float32, numVerify*kvStride)
	specFullV := make([]float32, numVerify*kvStride)
	qBatch := make([]float32, numVerify*qStride)
	tapHiddenBatch := make([]float32, numVerify*topo.HiddenSize)
	verifyTokens := make([]int32, numVerify)
	layerFaults := make([]int32, ctrl.NumLayers)
	targetLogits := make([]float32, numVerify*topo.VocabSize)

	curBonus := firstToken

	for len(generated) < maxNewTokens {
		basePos := ctrl.CommittedPos
		verifyTokens[0] = curBonus
		copy(verifyTokens[1:], draftTokens)

		var ringIdx, fullIdx int
		attnSummaries := make([]float32, numVerify)

		for lIdx, lSpec := range topo.Layers {
			isTap := tapSet[lIdx]
			if lSpec.Attn == AttnSliding {
				ring := ctrl.RingLayers[ringIdx]
				ringIdx++
				ring.BeginSpecStep()
				for s := 0; s < numVerify; s++ {
					pos := basePos + s
					tok := verifyTokens[s]
					if err := synthLayerKV(tok, pos, lIdx, kvStride, AttnSliding, kStep, vStep); err != nil {
						return nil, steps, totalAccepted, totalProposed, err
					}
					if err := ring.WriteToken(pos, kStep, vStep); err != nil {
						return nil, steps, totalAccepted, totalProposed, err
					}
					synthQueryVec(tok, pos, lIdx, qStride, qSingle)
					attnOut, err := ring.AttendTiledOnlineSoftmax(qSingle, pos, scale)
					if err != nil {
						return nil, steps, totalAccepted, totalProposed, err
					}
					var sum float32
					for _, v := range attnOut {
						sum += v
					}
					attnSummaries[s] += sum
					if isTap {
						synthTapHidden(tok, pos, lIdx, topo.HiddenSize, sum, tapHiddenBatch[s*topo.HiddenSize:(s+1)*topo.HiddenSize])
					}
				}
			} else {
				full := ctrl.FullLayers[fullIdx]
				fullIdx++
				for s := 0; s < numVerify; s++ {
					pos := basePos + s
					tok := verifyTokens[s]
					if err := synthLayerKV(tok, pos, lIdx, kvStride, AttnFull,
						specFullK[s*kvStride:(s+1)*kvStride],
						specFullV[s*kvStride:(s+1)*kvStride],
					); err != nil {
						return nil, steps, totalAccepted, totalProposed, err
					}
					synthQueryVec(tok, pos, lIdx, qStride, qBatch[s*qStride:(s+1)*qStride])
				}
				if err := full.AppendSpecTokens(specFullK, specFullV, numVerify); err != nil {
					return nil, steps, totalAccepted, totalProposed, err
				}
				attnBatchOut, err := full.AttendVerifyMQA(qBatch, basePos, numVerify, nil, scale)
				if err != nil {
					return nil, steps, totalAccepted, totalProposed, err
				}
				for s := 0; s < numVerify; s++ {
					rowOut := attnBatchOut[s*qStride : (s+1)*qStride]
					var sum float32
					for _, v := range rowOut {
						sum += v
					}
					attnSummaries[s] += sum
					if isTap {
						synthTapHidden(verifyTokens[s], basePos+s, lIdx, topo.HiddenSize, sum, tapHiddenBatch[s*topo.HiddenSize:(s+1)*topo.HiddenSize])
					}
				}
			}

			if isTap {
				if _, err := ctrl.Tap.CaptureLayer(lIdx, numVerify, tapHiddenBatch); err != nil {
					return nil, steps, totalAccepted, totalProposed, err
				}
			}
		}

		// Synthesize target verification logits conditioned on the attended KV state
		// and draft proposals (accepting a deterministic prefix and emitting a bonus token).
		for r := 0; r < numVerify; r++ {
			row := targetLogits[r*topo.VocabSize : (r+1)*topo.VocabSize]
			for v := range row {
				row[v] = -10.0
			}
			summaryBits := uint32(EncodeBF16(attnSummaries[r]))
			// Deterministically accept all drafts on even steps and K-1 drafts on odd steps (when K > 1),
			// testing both full-accept and transactional KV rollback paths identically on colocated & disagg.
			acceptLimit := ctrl.DraftK
			if steps%2 == 1 && ctrl.DraftK > 1 {
				acceptLimit = ctrl.DraftK - 1
			}
			var winner int32
			if r < acceptLimit {
				winner = draftTokens[r]
			} else {
				cand := int32((uint32(verifyTokens[r])*37 + uint32(basePos+r)*13 + summaryBits + 19) % uint32(topo.VocabSize))
				if cand <= 0 {
					cand = 1
				}
				if r < ctrl.DraftK && cand == draftTokens[r] {
					cand = (cand + 1) % int32(topo.VocabSize)
					if cand == 0 {
						cand = 1
					}
				}
				winner = cand
			}
			row[winner] = 25.0
		}

		stepRes, err := ctrl.ExecuteStep(draftTokens, targetLogits, layerFaults)
		if err != nil {
			return nil, steps, totalAccepted, totalProposed, err
		}

		steps++
		totalProposed += ctrl.DraftK
		totalAccepted += stepRes.AcceptedCount

		for _, tok := range stepRes.CommittedTokens {
			if len(generated) < maxNewTokens {
				generated = append(generated, tok)
			}
		}
		curBonus = stepRes.BonusToken
		draftTokens = stepRes.NextDraftTokens
	}

	return generated, steps, totalAccepted, totalProposed, nil
}

// PrefillWorker models a compute-optimized prefill instance (high-M Tensor Core /
// tcgen05 schedule) that executes prompt prefill and packs the compact KV + tap
// handoff envelope for disaggregated decode.
type PrefillWorker struct {
	ID         string
	Topology   *Topology
	DraftK     int
	MaxNewToks int

	mu                sync.Mutex
	completedPrefills int64
	totalPromptTokens int64
}

// NewPrefillWorker constructs a compute-optimized PrefillWorker for topo.
func NewPrefillWorker(id string, topo *Topology, draftK, maxNewToks int) (*PrefillWorker, error) {
	if topo == nil {
		var err error
		topo, err = defaultDisaggTopology()
		if err != nil {
			return nil, err
		}
	}
	if len(topo.Layers) == 0 {
		topo.PopulateLayers()
	}
	if err := topo.Validate(); err != nil {
		return nil, err
	}
	if draftK <= 0 {
		if topo.Draft != nil && topo.Draft.NumDraftTokens > 0 {
			draftK = topo.Draft.NumDraftTokens
		} else {
			draftK = 3
		}
	}
	if maxNewToks <= 0 {
		maxNewToks = 16
	}
	return &PrefillWorker{
		ID:         id,
		Topology:   topo,
		DraftK:     draftK,
		MaxNewToks: maxNewToks,
	}, nil
}

// RunPrefill executes prompt prefill on the PrefillWorker and packs the
// DisaggKVPayloads handoff envelope.
func (pw *PrefillWorker) RunPrefill(requestID string, promptTokens []int32) (*DisaggKVPayloads, *WholeStepSpecController, float64, error) {
	if pw == nil {
		return nil, nil, 0, errors.New("prefill worker: nil receiver")
	}
	if len(promptTokens) == 0 {
		return nil, nil, 0, errors.New("prefill worker: empty promptTokens")
	}
	start := time.Now()

	maxSeq := len(promptTokens) + pw.MaxNewToks + pw.DraftK + 32
	if pw.Topology.MaxSeqLen > maxSeq {
		maxSeq = pw.Topology.MaxSeqLen
	}
	ctrl, err := NewWholeStepSpecControllerFromTopology(pw.Topology, pw.DraftK, pw.Topology.SlidingWindow, maxSeq)
	if err != nil {
		return nil, nil, 0, err
	}

	firstTok, _, err := executePrefillPass(pw.Topology, ctrl, promptTokens)
	if err != nil {
		return nil, nil, 0, err
	}

	payload, err := PackDisaggHandoff(requestID, pw.Topology, ctrl, firstTok)
	if err != nil {
		return nil, nil, 0, err
	}

	elapsedMs := float64(time.Since(start).Microseconds()) / 1000.0
	if elapsedMs <= 0 {
		elapsedMs = 0.05
	}

	pw.mu.Lock()
	pw.completedPrefills++
	pw.totalPromptTokens += int64(len(promptTokens))
	pw.mu.Unlock()

	return payload, ctrl, elapsedMs, nil
}

// DecodeWorker models a latency-optimized decode instance that unpacks incoming
// DisaggKVPayloads envelopes into its hybrid KV caches (`SlidingRingKV` and
// `FullVerifyKV`) and `TapCollector` and executes speculative decoding.
type DecodeWorker struct {
	ID       string
	Topology *Topology
	DraftK   int

	mu               sync.Mutex
	completedDecodes int64
	totalGenTokens   int64
}

// NewDecodeWorker constructs a latency-optimized DecodeWorker for topo.
func NewDecodeWorker(id string, topo *Topology, draftK int) (*DecodeWorker, error) {
	if topo == nil {
		var err error
		topo, err = defaultDisaggTopology()
		if err != nil {
			return nil, err
		}
	}
	if len(topo.Layers) == 0 {
		topo.PopulateLayers()
	}
	if err := topo.Validate(); err != nil {
		return nil, err
	}
	if draftK <= 0 {
		if topo.Draft != nil && topo.Draft.NumDraftTokens > 0 {
			draftK = topo.Draft.NumDraftTokens
		} else {
			draftK = 3
		}
	}
	return &DecodeWorker{
		ID:       id,
		Topology: topo,
		DraftK:   draftK,
	}, nil
}

// RunDecode unpacks a DisaggKVPayloads handoff envelope and executes speculative
// decoding up to maxNewTokens.
func (dw *DecodeWorker) RunDecode(payload *DisaggKVPayloads, maxNewTokens int) ([]int32, *WholeStepSpecController, int, int, int, float64, error) {
	if dw == nil {
		return nil, nil, 0, 0, 0, 0, errors.New("decode worker: nil receiver")
	}
	if maxNewTokens <= 0 {
		maxNewTokens = 16
	}
	start := time.Now()

	ctrl, firstTok, tapVec, err := UnpackDisaggHandoff(payload, dw.Topology, dw.DraftK, maxNewTokens)
	if err != nil {
		return nil, nil, 0, 0, 0, 0, err
	}

	genTokens, steps, accepted, proposed, err := executeSpecDecodeLoop(dw.Topology, ctrl, firstTok, tapVec, maxNewTokens)
	if err != nil {
		return nil, nil, 0, 0, 0, 0, err
	}

	elapsedMs := float64(time.Since(start).Microseconds()) / 1000.0
	if elapsedMs <= 0 {
		elapsedMs = 0.05
	}

	dw.mu.Lock()
	dw.completedDecodes++
	dw.totalGenTokens += int64(len(genTokens))
	dw.mu.Unlock()

	return genTokens, ctrl, steps, accepted, proposed, elapsedMs, nil
}

// RunColocated executes both prefill and speculative decode on a single colocated
// WholeStepSpecController as a bit-exact reference for disaggregated execution.
func RunColocated(topo *Topology, promptTokens []int32, maxNewTokens, draftK int) ([]int32, *WholeStepSpecController, error) {
	if topo == nil {
		var err error
		topo, err = defaultDisaggTopology()
		if err != nil {
			return nil, nil, err
		}
	}
	if len(topo.Layers) == 0 {
		topo.PopulateLayers()
	}
	if err := topo.Validate(); err != nil {
		return nil, nil, err
	}
	if draftK <= 0 {
		if topo.Draft != nil && topo.Draft.NumDraftTokens > 0 {
			draftK = topo.Draft.NumDraftTokens
		} else {
			draftK = 3
		}
	}
	if maxNewTokens <= 0 {
		maxNewTokens = 16
	}

	maxSeq := len(promptTokens) + maxNewTokens + draftK + 32
	if topo.MaxSeqLen > maxSeq {
		maxSeq = topo.MaxSeqLen
	}
	ctrl, err := NewWholeStepSpecControllerFromTopology(topo, draftK, topo.SlidingWindow, maxSeq)
	if err != nil {
		return nil, nil, err
	}

	firstTok, tapVec, err := executePrefillPass(topo, ctrl, promptTokens)
	if err != nil {
		return nil, nil, err
	}

	genTokens, _, _, _, err := executeSpecDecodeLoop(topo, ctrl, firstTok, tapVec, maxNewTokens)
	if err != nil {
		return nil, nil, err
	}
	return genTokens, ctrl, nil
}

// CompareControllersBitExact verifies that two WholeStepSpecController instances
// have bit-identical CommittedPos, SlidingRingKV slots/tags, FullVerifyKV rows,
// and TapCollector buffers.
func CompareControllersBitExact(a, b *WholeStepSpecController) error {
	if a == nil || b == nil {
		return errors.New("compare controllers: nil controller")
	}
	if a.CommittedPos != b.CommittedPos {
		return fmt.Errorf("CommittedPos mismatch: %d != %d", a.CommittedPos, b.CommittedPos)
	}
	if len(a.RingLayers) != len(b.RingLayers) {
		return fmt.Errorf("RingLayers count mismatch: %d != %d", len(a.RingLayers), len(b.RingLayers))
	}
	for i := range a.RingLayers {
		ra := a.RingLayers[i]
		rb := b.RingLayers[i]
		if ra.CommittedPos != rb.CommittedPos || ra.WindowSize != rb.WindowSize {
			return fmt.Errorf("ring layer %d metadata mismatch", i)
		}
		for s := 0; s < ra.WindowSize; s++ {
			if ra.SlotPosTag[s] != rb.SlotPosTag[s] {
				return fmt.Errorf("ring layer %d slot %d posTag %d != %d", i, s, ra.SlotPosTag[s], rb.SlotPosTag[s])
			}
		}
		for idx := range ra.K {
			if math.Float32bits(ra.K[idx]) != math.Float32bits(rb.K[idx]) {
				return fmt.Errorf("ring layer %d K[%d] bits 0x%08x != 0x%08x", i, idx, math.Float32bits(ra.K[idx]), math.Float32bits(rb.K[idx]))
			}
			if math.Float32bits(ra.V[idx]) != math.Float32bits(rb.V[idx]) {
				return fmt.Errorf("ring layer %d V[%d] bits 0x%08x != 0x%08x", i, idx, math.Float32bits(ra.V[idx]), math.Float32bits(rb.V[idx]))
			}
		}
	}
	if len(a.FullLayers) != len(b.FullLayers) {
		return fmt.Errorf("FullLayers count mismatch: %d != %d", len(a.FullLayers), len(b.FullLayers))
	}
	for i := range a.FullLayers {
		fa := a.FullLayers[i]
		fb := b.FullLayers[i]
		if fa.CommittedLen != fb.CommittedLen {
			return fmt.Errorf("full layer %d CommittedLen %d != %d", i, fa.CommittedLen, fb.CommittedLen)
		}
		activeElems := fa.CommittedLen * fa.NumKVHeads * fa.HeadDim
		for idx := 0; idx < activeElems; idx++ {
			if math.Float32bits(fa.K[idx]) != math.Float32bits(fb.K[idx]) {
				return fmt.Errorf("full layer %d K[%d] bits 0x%08x != 0x%08x", i, idx, math.Float32bits(fa.K[idx]), math.Float32bits(fb.K[idx]))
			}
			if math.Float32bits(fa.V[idx]) != math.Float32bits(fb.V[idx]) {
				return fmt.Errorf("full layer %d V[%d] bits 0x%08x != 0x%08x", i, idx, math.Float32bits(fa.V[idx]), math.Float32bits(fb.V[idx]))
			}
		}
	}
	if len(a.Tap.Buffer) != len(b.Tap.Buffer) {
		return fmt.Errorf("tap buffer len %d != %d", len(a.Tap.Buffer), len(b.Tap.Buffer))
	}
	for idx := range a.Tap.Buffer {
		if math.Float32bits(a.Tap.Buffer[idx]) != math.Float32bits(b.Tap.Buffer[idx]) {
			return fmt.Errorf("tap buffer[%d] bits 0x%08x != 0x%08x", idx, math.Float32bits(a.Tap.Buffer[idx]), math.Float32bits(b.Tap.Buffer[idx]))
		}
	}
	return nil
}

// DisaggRequest describes an inference request submitted to DisaggCoordinator.
type DisaggRequest struct {
	RequestID    string  `json:"request_id"`
	PromptTokens []int32 `json:"prompt_tokens"`
	MaxNewTokens int     `json:"max_new_tokens"`
}

// DisaggResponse reports the generated tokens, KV wire handoff metrics, fabric
// transfer timing, and worker attribution for a disaggregated request.
type DisaggResponse struct {
	RequestID           string            `json:"request_id"`
	PrefillWorkerID     string            `json:"prefill_worker_id"`
	DecodeWorkerID      string            `json:"decode_worker_id"`
	PromptTokens        int               `json:"prompt_tokens"`
	GeneratedTokens     []int32           `json:"generated_tokens"`
	FirstToken          int32             `json:"first_token"`
	SpecSteps           int               `json:"spec_steps"`
	SpecAcceptedTokens  int               `json:"spec_accepted_tokens"`
	SpecProposedTokens  int               `json:"spec_proposed_tokens"`
	RawBF16KVBytes      int64             `json:"raw_bf16_kv_bytes"`
	TransferredBytes    int64             `json:"transferred_bytes"`
	SavingsRatio        float64           `json:"savings_ratio"`
	CompressionFactor   float64           `json:"compression_factor"`
	ChecksumFNV64       uint64            `json:"checksum_fnv64"`
	LinkBandwidthGBs    float64           `json:"link_bandwidth_gbs"`
	LinkTransferUs      float64           `json:"link_transfer_us"`
	NaiveBF16TransferUs float64           `json:"naive_bf16_transfer_us"`
	PrefillMs           float64           `json:"prefill_ms"`
	TTFTMs              float64           `json:"ttft_ms"`
	DecodeMs            float64           `json:"decode_ms"`
	DecodeTPOTMs        float64           `json:"decode_tpot_ms"`
	TotalLatencyMs      float64           `json:"total_latency_ms"`
	Handoff             *DisaggKVPayloads `json:"handoff,omitempty"`
}

// DisaggCoordinatorConfig configures a DisaggCoordinator pool.
type DisaggCoordinatorConfig struct {
	Topology          *Topology
	NumPrefillWorkers int
	NumDecodeWorkers  int
	DraftK            int
	DefaultMaxNewToks int
	LinkBandwidthGBs  float64 // e.g. 1800 GB/s NVLink 5, 900 GB/s NVLink 4, or 50 GB/s (400 Gbps RoCE/IB)
}

type disaggPrefillTask struct {
	ctx    context.Context
	req    DisaggRequest
	doneCh chan disaggResult
}

type disaggHandoffEnvelope struct {
	ctx             context.Context
	req             DisaggRequest
	prefillWorkerID string
	payload         *DisaggKVPayloads
	prefillMs       float64
	linkTransferUs  float64
	naiveTransferUs float64
	doneCh          chan disaggResult
}

type disaggResult struct {
	resp *DisaggResponse
	err  error
}

// DisaggCoordinator routes incoming DisaggRequest items across a pool of
// compute-optimized PrefillWorker instances, streams packed DisaggKVPayloads
// over a simulated NVLink/RDMA fabric channel into a pool of latency-optimized
// DecodeWorker instances, and collects disaggregated telemetry.
type DisaggCoordinator struct {
	cfg            DisaggCoordinatorConfig
	prefillWorkers []*PrefillWorker
	decodeWorkers  []*DecodeWorker
	prefillCh      chan disaggPrefillTask
	fabricCh       chan disaggHandoffEnvelope
	stopCh         chan struct{}
	wg             sync.WaitGroup

	mu         sync.Mutex
	reqCounter int64
}

func defaultDisaggTopology() (*Topology, error) {
	topo, err := PresetTopology("small")
	if err != nil {
		return nil, err
	}
	// Use a 3:1 sliding-to-full hybrid attention schedule (GlobalAttnEveryN = 4)
	// matching the production hybrid megakernel architecture.
	topo.GlobalAttnEveryN = 4
	topo.Layers = nil
	topo.PopulateLayers()
	return topo, nil
}

// NewDisaggCoordinator constructs and starts a disaggregated prefill/decode worker pool.
func NewDisaggCoordinator(cfg DisaggCoordinatorConfig) (*DisaggCoordinator, error) {
	if cfg.Topology == nil {
		topo, err := defaultDisaggTopology()
		if err != nil {
			return nil, err
		}
		cfg.Topology = topo
	}
	if len(cfg.Topology.Layers) == 0 {
		cfg.Topology.PopulateLayers()
	}
	if err := cfg.Topology.Validate(); err != nil {
		return nil, err
	}
	if cfg.NumPrefillWorkers <= 0 {
		cfg.NumPrefillWorkers = 2
	}
	if cfg.NumDecodeWorkers <= 0 {
		cfg.NumDecodeWorkers = 2
	}
	if cfg.DraftK <= 0 {
		if cfg.Topology.Draft != nil && cfg.Topology.Draft.NumDraftTokens > 0 {
			cfg.DraftK = cfg.Topology.Draft.NumDraftTokens
		} else {
			cfg.DraftK = 3
		}
	}
	if cfg.DefaultMaxNewToks <= 0 {
		cfg.DefaultMaxNewToks = 16
	}
	if cfg.LinkBandwidthGBs <= 0 {
		cfg.LinkBandwidthGBs = 900.0
	}

	pWorkers := make([]*PrefillWorker, cfg.NumPrefillWorkers)
	for i := 0; i < cfg.NumPrefillWorkers; i++ {
		pw, err := NewPrefillWorker(fmt.Sprintf("prefill-%d", i), cfg.Topology, cfg.DraftK, cfg.DefaultMaxNewToks)
		if err != nil {
			return nil, err
		}
		pWorkers[i] = pw
	}

	dWorkers := make([]*DecodeWorker, cfg.NumDecodeWorkers)
	for i := 0; i < cfg.NumDecodeWorkers; i++ {
		dw, err := NewDecodeWorker(fmt.Sprintf("decode-%d", i), cfg.Topology, cfg.DraftK)
		if err != nil {
			return nil, err
		}
		dWorkers[i] = dw
	}

	coord := &DisaggCoordinator{
		cfg:            cfg,
		prefillWorkers: pWorkers,
		decodeWorkers:  dWorkers,
		prefillCh:      make(chan disaggPrefillTask, 256),
		fabricCh:       make(chan disaggHandoffEnvelope, 256),
		stopCh:         make(chan struct{}),
	}

	for _, pw := range pWorkers {
		coord.wg.Add(1)
		go coord.prefillWorkerLoop(pw)
	}
	for _, dw := range dWorkers {
		coord.wg.Add(1)
		go coord.decodeWorkerLoop(dw)
	}

	return coord, nil
}

// Close shuts down the prefill and decode worker pools cleanly.
func (dc *DisaggCoordinator) Close() error {
	select {
	case <-dc.stopCh:
		return nil
	default:
		close(dc.stopCh)
	}
	dc.wg.Wait()
	return nil
}

func (dc *DisaggCoordinator) prefillWorkerLoop(pw *PrefillWorker) {
	defer dc.wg.Done()
	for {
		select {
		case <-dc.stopCh:
			return
		case task := <-dc.prefillCh:
			if err := task.ctx.Err(); err != nil {
				task.doneCh <- disaggResult{err: err}
				continue
			}
			payload, _, prefillMs, err := pw.RunPrefill(task.req.RequestID, task.req.PromptTokens)
			if err != nil {
				task.doneCh <- disaggResult{err: err}
				continue
			}

			// Model wire transfer time over NVLink/RDMA fabric (Bytes / (GB/s * 1e9) * 1e6 = Bytes / (GB/s * 1e3) µs).
			linkUs := float64(payload.TransferredBytes) / (dc.cfg.LinkBandwidthGBs * 1e3)
			naiveUs := float64(payload.RawBF16KVBytes) / (dc.cfg.LinkBandwidthGBs * 1e3)

			env := disaggHandoffEnvelope{
				ctx:             task.ctx,
				req:             task.req,
				prefillWorkerID: pw.ID,
				payload:         payload,
				prefillMs:       prefillMs,
				linkTransferUs:  linkUs,
				naiveTransferUs: naiveUs,
				doneCh:          task.doneCh,
			}
			select {
			case dc.fabricCh <- env:
			case <-task.ctx.Done():
				task.doneCh <- disaggResult{err: task.ctx.Err()}
			case <-dc.stopCh:
				task.doneCh <- disaggResult{err: errors.New("disagg coordinator closed")}
				return
			}
		}
	}
}

func (dc *DisaggCoordinator) decodeWorkerLoop(dw *DecodeWorker) {
	defer dc.wg.Done()
	for {
		select {
		case <-dc.stopCh:
			return
		case env := <-dc.fabricCh:
			if err := env.ctx.Err(); err != nil {
				env.doneCh <- disaggResult{err: err}
				continue
			}
			genToks, _, steps, accepted, proposed, decodeMs, err := dw.RunDecode(env.payload, env.req.MaxNewTokens)
			if err != nil {
				env.doneCh <- disaggResult{err: err}
				continue
			}

			ttftMs := env.prefillMs + (env.linkTransferUs / 1000.0)
			var tpotMs float64
			if len(genToks) > 1 {
				tpotMs = decodeMs / float64(len(genToks)-1)
			} else {
				tpotMs = decodeMs
			}
			totalMs := ttftMs + decodeMs

			env.doneCh <- disaggResult{
				resp: &DisaggResponse{
					RequestID:           env.req.RequestID,
					PrefillWorkerID:     env.prefillWorkerID,
					DecodeWorkerID:      dw.ID,
					PromptTokens:        env.payload.PromptLen,
					GeneratedTokens:     genToks,
					FirstToken:          env.payload.FirstToken,
					SpecSteps:           steps,
					SpecAcceptedTokens:  accepted,
					SpecProposedTokens:  proposed,
					RawBF16KVBytes:      env.payload.RawBF16KVBytes,
					TransferredBytes:    env.payload.TransferredBytes,
					SavingsRatio:        env.payload.SavingsRatio,
					CompressionFactor:   env.payload.CompressionFactor,
					ChecksumFNV64:       env.payload.ChecksumFNV64,
					LinkBandwidthGBs:    dc.cfg.LinkBandwidthGBs,
					LinkTransferUs:      env.linkTransferUs,
					NaiveBF16TransferUs: env.naiveTransferUs,
					PrefillMs:           env.prefillMs,
					TTFTMs:              ttftMs,
					DecodeMs:            decodeMs,
					DecodeTPOTMs:        tpotMs,
					TotalLatencyMs:      totalMs,
					Handoff:             env.payload,
				},
			}
		}
	}
}

// Submit routes a DisaggRequest through the PrefillWorker pool, across the
// simulated NVLink/RDMA fabric channel, and into the DecodeWorker pool.
func (dc *DisaggCoordinator) Submit(ctx context.Context, req DisaggRequest) (*DisaggResponse, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if len(req.PromptTokens) == 0 {
		return nil, errors.New("disagg coordinator: empty prompt_tokens")
	}
	if req.MaxNewTokens <= 0 {
		req.MaxNewTokens = dc.cfg.DefaultMaxNewToks
	}

	dc.mu.Lock()
	dc.reqCounter++
	if req.RequestID == "" {
		req.RequestID = fmt.Sprintf("disagg-req-%d", dc.reqCounter)
	}
	dc.mu.Unlock()

	task := disaggPrefillTask{
		ctx:    ctx,
		req:    req,
		doneCh: make(chan disaggResult, 1),
	}

	select {
	case dc.prefillCh <- task:
	case <-ctx.Done():
		return nil, ctx.Err()
	case <-dc.stopCh:
		return nil, errors.New("disagg coordinator closed")
	}

	select {
	case res := <-task.doneCh:
		return res.resp, res.err
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

// SerializeHandoffWire encodes a DisaggKVPayloads header and binary KV/tap
// buffers into a single contiguous wire byte slice for RDMA/NVLink framing.
func SerializeHandoffWire(p *DisaggKVPayloads) ([]byte, error) {
	if err := p.VerifyChecksum(); err != nil {
		return nil, err
	}
	var out []byte
	var hdr [32]byte
	binary.LittleEndian.PutUint64(hdr[0:8], p.ChecksumFNV64)
	binary.LittleEndian.PutUint32(hdr[8:12], uint32(p.PromptLen))
	binary.LittleEndian.PutUint32(hdr[12:16], uint32(p.SlidingWindow))
	binary.LittleEndian.PutUint32(hdr[16:20], uint32(p.NumLayers))
	binary.LittleEndian.PutUint32(hdr[20:24], uint32(p.FirstToken))
	binary.LittleEndian.PutUint64(hdr[24:32], uint64(p.TransferredBytes))
	out = append(out, hdr[:]...)

	for _, u := range p.TapVectorsBF16 {
		var b [2]byte
		binary.LittleEndian.PutUint16(b[:], u)
		out = append(out, b[:]...)
	}
	for _, l := range p.Layers {
		if l.AttnKind == AttnSliding {
			for _, u := range l.RingKBF16 {
				var b [2]byte
				binary.LittleEndian.PutUint16(b[:], u)
				out = append(out, b[:]...)
			}
			for _, u := range l.RingVBF16 {
				var b [2]byte
				binary.LittleEndian.PutUint16(b[:], u)
				out = append(out, b[:]...)
			}
		} else {
			out = append(out, l.FullKData...)
			out = append(out, l.FullKScales...)
			out = append(out, l.FullVData...)
			out = append(out, l.FullVScales...)
		}
	}
	return out, nil
}

// DisaggCLIReport summarizes a disaggregated prefill/decode simulation run from `mk disagg`.
type DisaggCLIReport struct {
	Preset              string  `json:"preset"`
	PromptLen           int     `json:"prompt_len"`
	SlidingWindow       int     `json:"sliding_window"`
	GenTokens           int     `json:"gen_tokens"`
	DraftK              int     `json:"draft_k"`
	Requests            int     `json:"requests"`
	PrefillWorkers      int     `json:"prefill_workers"`
	DecodeWorkers       int     `json:"decode_workers"`
	NumLayers           int     `json:"num_layers"`
	NumSlidingLayers    int     `json:"num_sliding_layers"`
	NumFullLayers       int     `json:"num_full_layers"`
	RawBF16KVBytes      int64   `json:"raw_bf16_kv_bytes"`
	TransferredBytes    int64   `json:"transferred_bytes"`
	SavingsBytes        int64   `json:"savings_bytes"`
	SavingsRatio        float64 `json:"savings_ratio"`
	CompressionFactor   float64 `json:"compression_factor"`
	LinkBandwidthGBs    float64 `json:"link_bandwidth_gbs"`
	LinkTransferUs      float64 `json:"link_transfer_us"`
	NaiveBF16TransferUs float64 `json:"naive_bf16_transfer_us"`
	MeanTTFTMs          float64 `json:"mean_ttft_ms"`
	P50TTFTMs           float64 `json:"p50_ttft_ms"`
	P95TTFTMs           float64 `json:"p95_ttft_ms"`
	MeanDecodeTPOTMs    float64 `json:"mean_decode_tpot_ms"`
	P50DecodeTPOTMs     float64 `json:"p50_decode_tpot_ms"`
	P95DecodeTPOTMs     float64 `json:"p95_decode_tpot_ms"`
	ColocatedExactMatch bool    `json:"colocated_exact_match"`
	ChecksumVerified    bool    `json:"checksum_verified"`
}

func runDisaggCmd(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("disagg", flag.ContinueOnError)
	fs.SetOutput(stderr)

	preset := fs.String("preset", "small", "structural topology preset (small, medium, extended)")
	configPath := fs.String("config", "", "optional path to topology config.json")
	promptLen := fs.Int("prompt-len", 4096, "prompt sequence length L for prefill")
	windowOverride := fs.Int("window", 0, "override sliding window size W (0 uses topology sliding_window)")
	genTokens := fs.Int("gen-tokens", 16, "number of tokens to generate per request")
	draftK := fs.Int("draft-k", 3, "speculative draft tokens per decode step")
	requests := fs.Int("requests", 8, "number of concurrent requests to run across disagg pools")
	prefillWorkers := fs.Int("prefill-workers", 2, "number of compute-optimized prefill workers")
	decodeWorkers := fs.Int("decode-workers", 2, "number of latency-optimized decode workers")
	linkGBs := fs.Float64("link-gbs", 900.0, "NVLink/RDMA fabric bandwidth in GB/s (e.g. 1800 NVLink5, 900 NVLink4, 50 RoCE)")
	jsonOut := fs.Bool("json", false, "emit disaggregated benchmark report as JSON")

	if err := fs.Parse(args); err != nil {
		return err
	}
	if *promptLen <= 0 || *genTokens <= 0 || *requests <= 0 || *linkGBs <= 0 {
		return fmt.Errorf("disagg: -prompt-len (%d), -gen-tokens (%d), -requests (%d), and -link-gbs (%.1f) must be > 0",
			*promptLen, *genTokens, *requests, *linkGBs)
	}

	topo, err := ResolveTopology(*configPath, *preset)
	if err != nil {
		return err
	}
	if strings.TrimSpace(*configPath) == "" && strings.EqualFold(strings.TrimSpace(*preset), "small") && topo.GlobalAttnEveryN < 4 && topo.NumLayers >= 4 {
		topo.GlobalAttnEveryN = 4
		topo.Layers = nil
	}
	if *windowOverride > 0 {
		topo.SlidingWindow = *windowOverride
		topo.Layers = nil
	}
	topo.PopulateLayers()
	if err := topo.Validate(); err != nil {
		return err
	}

	coord, err := NewDisaggCoordinator(DisaggCoordinatorConfig{
		Topology:          topo,
		NumPrefillWorkers: *prefillWorkers,
		NumDecodeWorkers:  *decodeWorkers,
		DraftK:            *draftK,
		DefaultMaxNewToks: *genTokens,
		LinkBandwidthGBs:  *linkGBs,
	})
	if err != nil {
		return err
	}
	defer func() {
		if closeErr := coord.Close(); closeErr != nil {
			return
		}
	}()

	resps := make([]*DisaggResponse, *requests)
	prompts := make([][]int32, *requests)
	for r := 0; r < *requests; r++ {
		toks := make([]int32, *promptLen)
		for i := 0; i < *promptLen; i++ {
			toks[i] = int32(((r+1)*131+i*17+11)%(topo.VocabSize-2)) + 1
		}
		prompts[r] = toks
	}

	var wg sync.WaitGroup
	var firstErr error
	var errOnce sync.Once

	for r := 0; r < *requests; r++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			resp, err := coord.Submit(context.Background(), DisaggRequest{
				RequestID:    fmt.Sprintf("disagg-%d", idx),
				PromptTokens: prompts[idx],
				MaxNewTokens: *genTokens,
			})
			if err != nil {
				errOnce.Do(func() { firstErr = err })
				return
			}
			resps[idx] = resp
		}(r)
	}
	wg.Wait()
	if firstErr != nil {
		return firstErr
	}

	// Verify bit-exact equivalence between Request 0's disaggregated run and colocated execution.
	colocatedToks, colocatedCtrl, err := RunColocated(topo, prompts[0], *genTokens, *draftK)
	if err != nil {
		return fmt.Errorf("colocated verification run: %w", err)
	}
	dwVerify, err := NewDecodeWorker("verify-decode", topo, *draftK)
	if err != nil {
		return err
	}
	disaggToks, disaggCtrl, _, _, _, _, err := dwVerify.RunDecode(resps[0].Handoff, *genTokens)
	if err != nil {
		return err
	}
	exactMatch := equalInt32Slice(colocatedToks, resps[0].GeneratedTokens) &&
		equalInt32Slice(colocatedToks, disaggToks) &&
		CompareControllersBitExact(colocatedCtrl, disaggCtrl) == nil

	ttfts := make([]float64, 0, len(resps))
	tpots := make([]float64, 0, len(resps))
	var sumTTFT, sumTPOT float64
	checksumOK := true
	for _, r := range resps {
		ttfts = append(ttfts, r.TTFTMs)
		tpots = append(tpots, r.DecodeTPOTMs)
		sumTTFT += r.TTFTMs
		sumTPOT += r.DecodeTPOTMs
		if r.Handoff == nil || r.Handoff.VerifyChecksum() != nil {
			checksumOK = false
		}
	}
	sort.Float64s(ttfts)
	sort.Float64s(tpots)
	n := float64(len(resps))

	first := resps[0]
	report := DisaggCLIReport{
		Preset:              *preset,
		PromptLen:           *promptLen,
		SlidingWindow:       topo.SlidingWindow,
		GenTokens:           *genTokens,
		DraftK:              *draftK,
		Requests:            *requests,
		PrefillWorkers:      *prefillWorkers,
		DecodeWorkers:       *decodeWorkers,
		NumLayers:           topo.NumLayers,
		NumSlidingLayers:    topo.NumSlidingLayers(),
		NumFullLayers:       topo.NumFullLayers(),
		RawBF16KVBytes:      first.RawBF16KVBytes,
		TransferredBytes:    first.TransferredBytes,
		SavingsBytes:        first.RawBF16KVBytes - first.TransferredBytes,
		SavingsRatio:        first.SavingsRatio,
		CompressionFactor:   first.CompressionFactor,
		LinkBandwidthGBs:    *linkGBs,
		LinkTransferUs:      first.LinkTransferUs,
		NaiveBF16TransferUs: first.NaiveBF16TransferUs,
		MeanTTFTMs:          sumTTFT / n,
		P50TTFTMs:           percentileFloat64(ttfts, 0.50),
		P95TTFTMs:           percentileFloat64(ttfts, 0.95),
		MeanDecodeTPOTMs:    sumTPOT / n,
		P50DecodeTPOTMs:     percentileFloat64(tpots, 0.50),
		P95DecodeTPOTMs:     percentileFloat64(tpots, 0.95),
		ColocatedExactMatch: exactMatch,
		ChecksumVerified:    checksumOK,
	}

	if *jsonOut {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(report)
	}

	tw := tabwriter.NewWriter(stdout, 0, 4, 2, ' ', 0)
	if _, err := fmt.Fprintf(tw, "=== Prefill / Decode Disaggregation & KV Handoff Report ===\n"); err != nil {
		return err
	}
	if _, err := fmt.Fprintf(tw, "Topology:\tLayers=%d (Sliding=%d, Full=%d)\tSlidingWindow=%d\tPromptLen=%d\tGenTokens=%d\n",
		report.NumLayers, report.NumSlidingLayers, report.NumFullLayers, report.SlidingWindow, report.PromptLen, report.GenTokens); err != nil {
		return err
	}
	if _, err := fmt.Fprintf(tw, "Pools:\tPrefillWorkers=%d\tDecodeWorkers=%d\tRequests=%d\tDraftK=%d\n",
		report.PrefillWorkers, report.DecodeWorkers, report.Requests, report.DraftK); err != nil {
		return err
	}
	if _, err := fmt.Fprintf(tw, "KV Handoff:\tRawBF16=%d B\tTransferred=%d B\tSavings=%.2f%%\tCompression=%.2fx\n",
		report.RawBF16KVBytes, report.TransferredBytes, report.SavingsRatio*100.0, report.CompressionFactor); err != nil {
		return err
	}
	if _, err := fmt.Fprintf(tw, "Fabric Link:\tBandwidth=%.1f GB/s\tTransfer=%.2f us (vs NaiveBF16=%.2f us)\n",
		report.LinkBandwidthGBs, report.LinkTransferUs, report.NaiveBF16TransferUs); err != nil {
		return err
	}
	if _, err := fmt.Fprintf(tw, "TTFT (ms):\tmean=%.3f\tp50=%.3f\tp95=%.3f\n",
		report.MeanTTFTMs, report.P50TTFTMs, report.P95TTFTMs); err != nil {
		return err
	}
	if _, err := fmt.Fprintf(tw, "Decode TPOT (ms):\tmean=%.3f\tp50=%.3f\tp95=%.3f\n",
		report.MeanDecodeTPOTMs, report.P50DecodeTPOTMs, report.P95DecodeTPOTMs); err != nil {
		return err
	}
	if _, err := fmt.Fprintf(tw, "Verification:\tColocatedExactMatch=%v\tChecksumVerified=%v\n",
		report.ColocatedExactMatch, report.ChecksumVerified); err != nil {
		return err
	}
	return tw.Flush()
}
