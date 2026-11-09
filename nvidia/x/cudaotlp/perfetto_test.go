package cudaotlp_test

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaotlp"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
)

type parsedTrackDesc struct {
	UUID         uint64
	ParentUUID   uint64
	Name         string
	SiblingMerge uint64
}

type parsedTrackEvent struct {
	Timestamp   uint64
	SeqID       uint64
	Type        uint64
	TrackUUID   uint64
	Name        string
	Category    string
	Annotations map[string]any
	FlowIDs     []uint64
}

type parsedPerfettoTrace struct {
	Packets    int
	ClearFlags int
	Tracks     map[uint64]parsedTrackDesc
	Events     []parsedTrackEvent
	SliceBegin int
	SliceEnd   int
	Instant    int
	MaxDepth   map[uint64]int
}

func parsePerfettoWire(t *testing.T, data []byte) *parsedPerfettoTrace {
	t.Helper()
	if len(data) == 0 {
		t.Fatal("empty .pftrace wire payload")
	}

	out := &parsedPerfettoTrace{
		Tracks:   make(map[uint64]parsedTrackDesc),
		MaxDepth: make(map[uint64]int),
	}

	skipField := func(buf []byte, wire uint32) ([]byte, error) {
		switch wire {
		case 0:
			_, n := binary.Uvarint(buf)
			if n <= 0 {
				return nil, errors.New("truncated varint")
			}
			return buf[n:], nil
		case 1:
			if len(buf) < 8 {
				return nil, errors.New("truncated fixed64")
			}
			return buf[8:], nil
		case 2:
			l, n := binary.Uvarint(buf)
			if n <= 0 || uint64(len(buf)-n) < l {
				return nil, errors.New("truncated bytes")
			}
			return buf[n+int(l):], nil
		case 5:
			if len(buf) < 4 {
				return nil, errors.New("truncated fixed32")
			}
			return buf[4:], nil
		default:
			return nil, fmt.Errorf("unsupported wire type %d", wire)
		}
	}

	parseAnnot := func(buf []byte) (string, any, error) {
		var name string
		var val any
		for len(buf) > 0 {
			tag, n := binary.Uvarint(buf)
			if n <= 0 {
				return "", nil, errors.New("bad DebugAnnotation tag")
			}
			buf = buf[n:]
			field := uint32(tag >> 3)
			wire := uint32(tag & 7)
			switch {
			case field == 10 && wire == 2:
				l, m := binary.Uvarint(buf)
				if m <= 0 || uint64(len(buf)-m) < l {
					return "", nil, errors.New("truncated DebugAnnotation.name")
				}
				name = string(buf[m : m+int(l)])
				buf = buf[m+int(l):]
			case field == 2 && wire == 0:
				v, m := binary.Uvarint(buf)
				if m <= 0 {
					return "", nil, errors.New("truncated DebugAnnotation.bool_value")
				}
				val = (v != 0)
				buf = buf[m:]
			case field == 3 && wire == 0:
				v, m := binary.Uvarint(buf)
				if m <= 0 {
					return "", nil, errors.New("truncated DebugAnnotation.uint_value")
				}
				val = v
				buf = buf[m:]
			case field == 4 && wire == 0:
				v, m := binary.Uvarint(buf)
				if m <= 0 {
					return "", nil, errors.New("truncated DebugAnnotation.int_value")
				}
				val = int64(v)
				buf = buf[m:]
			case field == 5 && wire == 1:
				if len(buf) < 8 {
					return "", nil, errors.New("truncated DebugAnnotation.double_value")
				}
				val = math.Float64frombits(binary.LittleEndian.Uint64(buf[:8]))
				buf = buf[8:]
			case field == 6 && wire == 2:
				l, m := binary.Uvarint(buf)
				if m <= 0 || uint64(len(buf)-m) < l {
					return "", nil, errors.New("truncated DebugAnnotation.string_value")
				}
				val = string(buf[m : m+int(l)])
				buf = buf[m+int(l):]
			case field == 7 && wire == 0:
				v, m := binary.Uvarint(buf)
				if m <= 0 {
					return "", nil, errors.New("truncated DebugAnnotation.pointer_value")
				}
				val = v
				buf = buf[m:]
			default:
				var err error
				buf, err = skipField(buf, wire)
				if err != nil {
					return "", nil, err
				}
			}
		}
		return name, val, nil
	}

	buf := data
	for len(buf) > 0 {
		tag, n := binary.Uvarint(buf)
		if n <= 0 {
			t.Fatalf("invalid top-level Trace tag")
		}
		buf = buf[n:]
		field := uint32(tag >> 3)
		wire := uint32(tag & 7)
		if field != 1 || wire != 2 {
			t.Fatalf("unexpected top-level Trace field=%d wire=%d, want field=1 wire=2", field, wire)
		}
		pktLen, m := binary.Uvarint(buf)
		if m <= 0 || uint64(len(buf)-m) < pktLen {
			t.Fatalf("truncated TracePacket")
		}
		pkt := buf[m : m+int(pktLen)]
		buf = buf[m+int(pktLen):]
		out.Packets++

		var ts, seqID, seqFlags uint64
		var hasTD, hasTE bool
		var td parsedTrackDesc
		var te parsedTrackEvent

		for len(pkt) > 0 {
			ptag, pn := binary.Uvarint(pkt)
			if pn <= 0 {
				t.Fatalf("invalid TracePacket tag")
			}
			pkt = pkt[pn:]
			pField := uint32(ptag >> 3)
			pWire := uint32(ptag & 7)
			switch {
			case pField == 8 && pWire == 0:
				v, vn := binary.Uvarint(pkt)
				if vn <= 0 {
					t.Fatalf("truncated TracePacket.timestamp")
				}
				ts = v
				pkt = pkt[vn:]
			case pField == 10 && pWire == 0:
				v, vn := binary.Uvarint(pkt)
				if vn <= 0 {
					t.Fatalf("truncated TracePacket.trusted_packet_sequence_id")
				}
				seqID = v
				pkt = pkt[vn:]
			case pField == 13 && pWire == 0:
				v, vn := binary.Uvarint(pkt)
				if vn <= 0 {
					t.Fatalf("truncated TracePacket.sequence_flags")
				}
				seqFlags = v
				pkt = pkt[vn:]
			case pField == 60 && pWire == 2:
				l, tm := binary.Uvarint(pkt)
				if tm <= 0 || uint64(len(pkt)-tm) < l {
					t.Fatalf("truncated TrackDescriptor")
				}
				tdBuf := pkt[tm : tm+int(l)]
				pkt = pkt[tm+int(l):]
				hasTD = true
				for len(tdBuf) > 0 {
					ttag, tn := binary.Uvarint(tdBuf)
					if tn <= 0 {
						t.Fatalf("invalid TrackDescriptor tag")
					}
					tdBuf = tdBuf[tn:]
					tField := uint32(ttag >> 3)
					tWire := uint32(ttag & 7)
					switch {
					case tField == 1 && tWire == 0:
						v, vn := binary.Uvarint(tdBuf)
						if vn <= 0 {
							t.Fatalf("truncated TrackDescriptor.uuid")
						}
						td.UUID = v
						tdBuf = tdBuf[vn:]
					case (tField == 2 || tField == 10) && tWire == 2:
						sl, sn := binary.Uvarint(tdBuf)
						if sn <= 0 || uint64(len(tdBuf)-sn) < sl {
							t.Fatalf("truncated TrackDescriptor.name")
						}
						td.Name = string(tdBuf[sn : sn+int(sl)])
						tdBuf = tdBuf[sn+int(sl):]
					case tField == 5 && tWire == 0:
						v, vn := binary.Uvarint(tdBuf)
						if vn <= 0 {
							t.Fatalf("truncated TrackDescriptor.parent_uuid")
						}
						td.ParentUUID = v
						tdBuf = tdBuf[vn:]
					case tField == 15 && tWire == 0:
						v, vn := binary.Uvarint(tdBuf)
						if vn <= 0 {
							t.Fatalf("truncated TrackDescriptor.sibling_merge_behavior")
						}
						td.SiblingMerge = v
						tdBuf = tdBuf[vn:]
					default:
						var err error
						tdBuf, err = skipField(tdBuf, tWire)
						if err != nil {
							t.Fatalf("skip TrackDescriptor field: %v", err)
						}
					}
				}
			case pField == 11 && pWire == 2:
				l, tm := binary.Uvarint(pkt)
				if tm <= 0 || uint64(len(pkt)-tm) < l {
					t.Fatalf("truncated TrackEvent")
				}
				teBuf := pkt[tm : tm+int(l)]
				pkt = pkt[tm+int(l):]
				hasTE = true
				te.Annotations = make(map[string]any)
				for len(teBuf) > 0 {
					etag, en := binary.Uvarint(teBuf)
					if en <= 0 {
						t.Fatalf("invalid TrackEvent tag")
					}
					teBuf = teBuf[en:]
					eField := uint32(etag >> 3)
					eWire := uint32(etag & 7)
					switch {
					case eField == 9 && eWire == 0:
						v, vn := binary.Uvarint(teBuf)
						if vn <= 0 {
							t.Fatalf("truncated TrackEvent.type")
						}
						te.Type = v
						teBuf = teBuf[vn:]
					case eField == 11 && eWire == 0:
						v, vn := binary.Uvarint(teBuf)
						if vn <= 0 {
							t.Fatalf("truncated TrackEvent.track_uuid")
						}
						te.TrackUUID = v
						teBuf = teBuf[vn:]
					case eField == 22 && eWire == 2:
						sl, sn := binary.Uvarint(teBuf)
						if sn <= 0 || uint64(len(teBuf)-sn) < sl {
							t.Fatalf("truncated TrackEvent.categories")
						}
						te.Category = string(teBuf[sn : sn+int(sl)])
						teBuf = teBuf[sn+int(sl):]
					case eField == 23 && eWire == 2:
						sl, sn := binary.Uvarint(teBuf)
						if sn <= 0 || uint64(len(teBuf)-sn) < sl {
							t.Fatalf("truncated TrackEvent.name")
						}
						te.Name = string(teBuf[sn : sn+int(sl)])
						teBuf = teBuf[sn+int(sl):]
					case eField == 4 && eWire == 2:
						dl, dn := binary.Uvarint(teBuf)
						if dn <= 0 || uint64(len(teBuf)-dn) < dl {
							t.Fatalf("truncated DebugAnnotation")
						}
						daBuf := teBuf[dn : dn+int(dl)]
						teBuf = teBuf[dn+int(dl):]
						k, v, err := parseAnnot(daBuf)
						if err != nil {
							t.Fatalf("parse DebugAnnotation: %v", err)
						}
						te.Annotations[k] = v
					case eField == 47 && eWire == 1:
						if len(teBuf) < 8 {
							t.Fatalf("truncated TrackEvent.flow_ids fixed64")
						}
						fid := binary.LittleEndian.Uint64(teBuf[:8])
						if fid == 0 {
							t.Fatalf("TrackEvent.flow_ids contained zero flow_id")
						}
						te.FlowIDs = append(te.FlowIDs, fid)
						teBuf = teBuf[8:]
					default:
						var err error
						teBuf, err = skipField(teBuf, eWire)
						if err != nil {
							t.Fatalf("skip TrackEvent field: %v", err)
						}
					}
				}
			default:
				var err error
				pkt, err = skipField(pkt, pWire)
				if err != nil {
					t.Fatalf("skip TracePacket field: %v", err)
				}
			}
		}

		if seqFlags != 0 {
			out.ClearFlags++
		}
		if hasTD {
			if td.UUID == 0 {
				t.Fatalf("TrackDescriptor with zero UUID")
			}
			if _, exists := out.Tracks[td.UUID]; exists {
				t.Fatalf("duplicate TrackDescriptor UUID %d", td.UUID)
			}
			out.Tracks[td.UUID] = td
		}
		if hasTE {
			te.Timestamp = ts
			te.SeqID = seqID
			if te.SeqID == 0 {
				t.Fatalf("TrackEvent on track %d missing trusted_packet_sequence_id", te.TrackUUID)
			}
			if _, ok := out.Tracks[te.TrackUUID]; !ok {
				t.Fatalf("TrackEvent references undefined track_uuid %d", te.TrackUUID)
			}
			switch te.Type {
			case 1:
				out.SliceBegin++
			case 2:
				out.SliceEnd++
			case 3:
				out.Instant++
			default:
				t.Fatalf("unexpected TrackEvent.type %d", te.Type)
			}
			out.Events = append(out.Events, te)
		}
	}

	// Verify acyclic TrackDescriptor parent hierarchy.
	for uuid, td := range out.Tracks {
		visited := map[uint64]bool{uuid: true}
		cur := td.ParentUUID
		for cur != 0 {
			if visited[cur] {
				t.Fatalf("cycle in TrackDescriptor parent_uuid chain starting at %d", uuid)
			}
			visited[cur] = true
			parent, ok := out.Tracks[cur]
			if !ok {
				t.Fatalf("TrackDescriptor %d (%q) references missing parent_uuid %d", uuid, td.Name, cur)
			}
			cur = parent.ParentUUID
		}
	}

	// Verify per-track LIFO stack discipline and monotonic timestamps.
	type openEntry struct {
		name  string
		start uint64
	}
	stacks := make(map[uint64][]openEntry)
	lastTs := make(map[uint64]uint64)
	hasTs := make(map[uint64]bool)

	for i, ev := range out.Events {
		if hasTs[ev.TrackUUID] && ev.Timestamp < lastTs[ev.TrackUUID] {
			t.Fatalf("event[%d] on track %d (%q) timestamp decreased: %d < %d",
				i, ev.TrackUUID, out.Tracks[ev.TrackUUID].Name, ev.Timestamp, lastTs[ev.TrackUUID])
		}
		lastTs[ev.TrackUUID] = ev.Timestamp
		hasTs[ev.TrackUUID] = true

		st := stacks[ev.TrackUUID]
		switch ev.Type {
		case 1: // SLICE_BEGIN
			st = append(st, openEntry{name: ev.Name, start: ev.Timestamp})
			stacks[ev.TrackUUID] = st
			if len(st) > out.MaxDepth[ev.TrackUUID] {
				out.MaxDepth[ev.TrackUUID] = len(st)
			}
		case 2: // SLICE_END
			if len(st) == 0 {
				t.Fatalf("event[%d] unmatched SLICE_END on track %d (%q) at ts %d",
					i, ev.TrackUUID, out.Tracks[ev.TrackUUID].Name, ev.Timestamp)
			}
			top := st[len(st)-1]
			if ev.Timestamp < top.start {
				t.Fatalf("event[%d] SLICE_END at %d < SLICE_BEGIN(%q) at %d on track %d",
					i, ev.Timestamp, top.name, top.start, ev.TrackUUID)
			}
			stacks[ev.TrackUUID] = st[:len(st)-1]
		}
	}
	for uuid, st := range stacks {
		if len(st) != 0 {
			t.Fatalf("track %d (%q) left %d unclosed slices at end of trace: %+v",
				uuid, out.Tracks[uuid].Name, len(st), st)
		}
	}

	return out
}

func (p *parsedPerfettoTrace) trackPath(uuid uint64) string {
	var parts []string
	cur := uuid
	for cur != 0 {
		td := p.Tracks[cur]
		parts = append(parts, td.Name)
		cur = td.ParentUUID
	}
	for i, j := 0, len(parts)-1; i < j; i, j = i+1, j-1 {
		parts[i], parts[j] = parts[j], parts[i]
	}
	return strings.Join(parts, "/")
}

func TestWritePerfettoSixLevelHierarchy(t *testing.T) {
	traceID := "4bf92f3577b34da6a3ce929d0e0e4736"
	sessionID := "0000000000000001"
	stepID := "0000000000000002"
	hostH2DID := "0000000000000003"
	layerID := "0000000000000004"
	opID := "0000000000000005"
	kernelID := "0000000000000006"
	gemmID := "0000000000000007"
	stageID := "0000000000000008"
	subLoadID := "0000000000000009"
	subReduceID := "000000000000000a"
	subStoreID := "000000000000000b"

	spans := []cudaotlp.Span{
		{
			TraceID:  traceID,
			SpanID:   sessionID,
			ParentID: "",
			Name:     "llama_infer.session",
			Start:    1_000_000,
			End:      2_000_000,
			Attrs: map[string]any{
				"span_kind":  cudaotlp.SpanKindCapture,
				"engine":     "llama-infer",
				"gpu.name":   "NVIDIA GB10",
				"gpu.arch":   "sm_121a",
				"model.name": "Llama-3.2-1B-Instruct",
			},
		},
		{
			TraceID:  traceID,
			SpanID:   stepID,
			ParentID: sessionID,
			Name:     "serve.step",
			Start:    1_050_000,
			End:      1_950_000,
			Attrs: map[string]any{
				"span_kind":  cudaotlp.SpanKindStep,
				"step.index": 0,
				"phase":      "decode",
			},
		},
		{
			TraceID:  traceID,
			SpanID:   hostH2DID,
			ParentID: stepID,
			Name:     "h2d",
			Start:    1_050_000,
			End:      1_080_000,
			Attrs: map[string]any{
				"span_kind": "host_phase",
				"phase":     "h2d",
			},
		},
		{
			TraceID:  traceID,
			SpanID:   layerID,
			ParentID: stepID,
			Name:     "serve.layer.00",
			Start:    1_100_000,
			End:      1_900_000,
			Attrs: map[string]any{
				"span_kind":   cudaotlp.SpanKindLayer,
				"layer.index": 0,
			},
		},
		{
			TraceID:  traceID,
			SpanID:   opID,
			ParentID: layerID,
			Name:     "serve.op.qkv_gemm",
			Start:    1_100_000,
			End:      1_850_000,
			Attrs: map[string]any{
				"span_kind": "op",
				"subsystem": "attn",
			},
		},
		{
			TraceID:  traceID,
			SpanID:   kernelID,
			ParentID: opID,
			Name:     "cuda.kernel.ServeRMSNorm",
			Start:    1_100_000,
			End:      1_500_000,
			Attrs: map[string]any{
				"span_kind":               cudaotlp.SpanKindKernel,
				"kernel.category":         "custom_cuda",
				"kernel.name":             "ServeRMSNorm",
				"pcsamp.top_stall_reason": "stall_long_scoreboard",
			},
			Events: []cudaotlp.Event{
				{
					Time: 1_250_000,
					Name: "sass_hot",
					Attrs: map[string]any{
						"pc_offset":    "0x0140",
						"stall_reason": "stall_long_scoreboard",
						"samples":      42,
					},
				},
			},
		},
		{
			TraceID:  traceID,
			SpanID:   gemmID,
			ParentID: opID,
			Name:     "cuda.kernel.cublaslt.qkv_gemm",
			Start:    1_520_000,
			End:      1_840_000,
			Attrs: map[string]any{
				"span_kind":               cudaotlp.SpanKindKernel,
				"kernel.category":         "cublaslt_gemm",
				"gemm.m":                  1,
				"gemm.n":                  3072,
				"gemm.k":                  2048,
				"gemm.achieved_tflops":    19.66,
				"gemm.achieved_dram_gbps": 245.5,
			},
		},
		{
			TraceID:  traceID,
			SpanID:   stageID,
			ParentID: kernelID,
			Name:     "rmsnorm",
			Start:    1_110_000,
			End:      1_490_000,
			Attrs: map[string]any{
				"span_kind":             cudaotlp.SpanKindIKETStage,
				"iket_depth":            0,
				"sm_id":                 2,
				"block_id":              0,
				"warp_id":               0,
				"warp_skew_from_min_ns": int64(320),
				"is_straggler_warp":     true,
				"iket.payload":          uint64(0x12345678),
			},
		},
		{
			TraceID:  traceID,
			SpanID:   subLoadID,
			ParentID: stageID,
			Name:     "rmsnorm.load_sum_sq",
			Start:    1_120_000,
			End:      1_240_000,
			Attrs: map[string]any{
				"span_kind":             cudaotlp.SpanKindIKETStage,
				"iket_depth":            1,
				"parent_stage":          "rmsnorm",
				"sm_id":                 2,
				"block_id":              0,
				"warp_id":               0,
				"warp_skew_from_min_ns": int64(64),
				"iket.payload":          uint64(2048),
			},
			Events: []cudaotlp.Event{
				{
					Time: 1_240_000,
					Name: "dag_flow_out",
					Attrs: map[string]any{
						"flow_id":    uint64(0x99aabbccddeeff01),
						"to_span_id": subReduceID,
					},
				},
			},
		},
		{
			TraceID:  traceID,
			SpanID:   subReduceID,
			ParentID: stageID,
			Name:     "rmsnorm.block_reduce",
			Start:    1_250_000,
			End:      1_360_000,
			Attrs: map[string]any{
				"span_kind":             cudaotlp.SpanKindIKETStage,
				"iket_depth":            1,
				"parent_stage":          "rmsnorm",
				"sm_id":                 2,
				"block_id":              0,
				"warp_id":               0,
				"warp_skew_from_min_ns": int64(128),
			},
			Events: []cudaotlp.Event{
				{
					Time: 1_250_000,
					Name: "dag_flow_in",
					Attrs: map[string]any{
						"flow_id":      uint64(0x99aabbccddeeff01),
						"from_span_id": subLoadID,
					},
				},
				{
					Time: 1_360_000,
					Name: "dag_flow_out",
					Attrs: map[string]any{
						"to_span_id": subStoreID,
					},
				},
			},
		},
		{
			TraceID:  traceID,
			SpanID:   subStoreID,
			ParentID: stageID,
			Name:     "rmsnorm.scale_pack_store",
			Start:    1_370_000,
			End:      1_480_000,
			Attrs: map[string]any{
				"span_kind":               cudaotlp.SpanKindIKETStage,
				"iket_depth":              1,
				"parent_stage":            "rmsnorm",
				"sm_id":                   2,
				"block_id":                0,
				"warp_id":                 0,
				"warp_skew_from_min_ns":   int64(128),
				"pcsamp.top_stall_reason": "stall_math_pipe_throttle",
			},
			Events: []cudaotlp.Event{
				{
					Time: 1_370_000,
					Name: "dag_flow_in",
					Attrs: map[string]any{
						"from_span_id": subReduceID,
					},
				},
			},
		},
	}

	var buf bytes.Buffer
	if err := cudaotlp.WritePerfetto(&buf, spans); err != nil {
		t.Fatalf("WritePerfetto: %v", err)
	}

	parsed := parsePerfettoWire(t, buf.Bytes())
	if parsed.SliceBegin != len(spans) || parsed.SliceEnd != len(spans) {
		t.Fatalf("SliceBegin=%d SliceEnd=%d, want %d/%d", parsed.SliceBegin, parsed.SliceEnd, len(spans), len(spans))
	}
	if parsed.Instant != 1 {
		t.Fatalf("Instant=%d, want 1 (sass_hot)", parsed.Instant)
	}

	// Verify 6-level TrackDescriptor hierarchy paths.
	wantTrackPaths := []string{
		"llama_infer.session",
		"llama_infer.session/serve.step",
		"llama_infer.session/serve.step/h2d",
		"llama_infer.session/serve.step/serve.layer.00",
		"llama_infer.session/serve.step/serve.layer.00/serve.op.qkv_gemm",
		"llama_infer.session/serve.step/serve.layer.00/serve.op.qkv_gemm/cuda.kernel.ServeRMSNorm",
		"llama_infer.session/serve.step/serve.layer.00/serve.op.qkv_gemm/cuda.kernel.cublaslt.qkv_gemm",
	}
	var kernelTrackUUID uint64
	pathSet := make(map[string]uint64)
	for uuid := range parsed.Tracks {
		p := parsed.trackPath(uuid)
		pathSet[p] = uuid
		if strings.HasSuffix(p, "/cuda.kernel.ServeRMSNorm") {
			kernelTrackUUID = uuid
		}
	}
	for _, wp := range wantTrackPaths {
		if _, ok := pathSet[wp]; !ok {
			t.Fatalf("missing TrackDescriptor path %q in %v", wp, pathSet)
		}
	}
	if kernelTrackUUID == 0 {
		t.Fatalf("did not find cuda.kernel.ServeRMSNorm track")
	}

	// Verify iket_stage (depth=0) and iket_substage (depth=1) stacked on the parent kernel track (depth 3).
	if gotDepth := parsed.MaxDepth[kernelTrackUUID]; gotDepth != 3 {
		t.Fatalf("kernel track max stack depth = %d, want 3 (Kernel -> Stage -> Sub-Stage)", gotDepth)
	}

	// Verify DebugAnnotations and flow_ids across events.
	eventsByName := make(map[string]parsedTrackEvent)
	for _, ev := range parsed.Events {
		if ev.Type == 1 {
			eventsByName[ev.Name] = ev
		}
	}

	gemmEv, ok := eventsByName["cuda.kernel.cublaslt.qkv_gemm"]
	if !ok {
		t.Fatalf("missing SLICE_BEGIN for cuda.kernel.cublaslt.qkv_gemm")
	}
	if got := gemmEv.Annotations["gemm.achieved_tflops"]; got != 19.66 {
		t.Fatalf("gemm.achieved_tflops = %v (%T), want 19.66", got, got)
	}
	if got := gemmEv.Annotations["gemm.achieved_dram_gbps"]; got != 245.5 {
		t.Fatalf("gemm.achieved_dram_gbps = %v (%T), want 245.5", got, got)
	}

	stageEv, ok := eventsByName["rmsnorm"]
	if !ok {
		t.Fatalf("missing SLICE_BEGIN for rmsnorm")
	}
	if got := stageEv.Annotations["warp_skew_from_min_ns"]; got != int64(320) {
		t.Fatalf("warp_skew_from_min_ns = %v (%T), want int64(320)", got, got)
	}
	if got := stageEv.Annotations["iket.payload"]; got != uint64(0x12345678) {
		t.Fatalf("iket.payload = %v (%T), want uint64(0x12345678)", got, got)
	}
	if got := stageEv.Annotations["is_straggler_warp"]; got != true {
		t.Fatalf("is_straggler_warp = %v (%T), want true", got, got)
	}

	storeEv, ok := eventsByName["rmsnorm.scale_pack_store"]
	if !ok {
		t.Fatalf("missing SLICE_BEGIN for rmsnorm.scale_pack_store")
	}
	if got := storeEv.Annotations["pcsamp.top_stall_reason"]; got != "stall_math_pipe_throttle" {
		t.Fatalf("pcsamp.top_stall_reason = %v, want stall_math_pipe_throttle", got)
	}

	// Verify flow_ids link rmsnorm.load_sum_sq -> rmsnorm.block_reduce -> rmsnorm.scale_pack_store.
	loadEv := eventsByName["rmsnorm.load_sum_sq"]
	reduceEv := eventsByName["rmsnorm.block_reduce"]
	if len(loadEv.FlowIDs) != 1 || loadEv.FlowIDs[0] != 0x99aabbccddeeff01 {
		t.Fatalf("load_sum_sq flow_ids = %#x, want [0x99aabbccddeeff01]", loadEv.FlowIDs)
	}
	if len(reduceEv.FlowIDs) != 2 || reduceEv.FlowIDs[0] != 0x99aabbccddeeff01 {
		t.Fatalf("block_reduce flow_ids = %#x, want [0x99aabbccddeeff01, <derived>]", reduceEv.FlowIDs)
	}
	if len(storeEv.FlowIDs) != 1 || storeEv.FlowIDs[0] != reduceEv.FlowIDs[1] {
		t.Fatalf("scale_pack_store flow_ids = %#x, want [%#x]", storeEv.FlowIDs, reduceEv.FlowIDs[1])
	}

	// Cross-check against iket.SummarizePerfettoTrace (independent parser oracle).
	summary, err := iket.SummarizePerfettoTrace(bytes.NewReader(buf.Bytes()))
	if err != nil {
		t.Fatalf("iket.SummarizePerfettoTrace oracle failed: %v", err)
	}
	if !strings.Contains(summary, "llama_infer.session/serve.step/serve.layer.00/serve.op.qkv_gemm/cuda.kernel.ServeRMSNorm\tslice_begin=5 slice_end=5 instant=1") {
		t.Fatalf("unexpected iket.SummarizePerfettoTrace output:\n%s", summary)
	}
}

func TestWritePerfettoMultiWarpAndStragglerSubTracks(t *testing.T) {
	traceID := "4bf92f3577b34da6a3ce929d0e0e4736"
	spans := []cudaotlp.Span{
		{
			TraceID: traceID,
			SpanID:  "0000000000000001",
			Name:    "llama_infer.session",
			Start:   10_000,
			End:     20_000,
			Attrs:   map[string]any{"span_kind": cudaotlp.SpanKindCapture},
		},
		{
			TraceID:  traceID,
			SpanID:   "0000000000000002",
			ParentID: "0000000000000001",
			Name:     "llama_infer.step.prefill",
			Start:    10_000,
			End:      20_000,
			Attrs:    map[string]any{"span_kind": cudaotlp.SpanKindPrefill},
		},
		{
			TraceID:  traceID,
			SpanID:   "0000000000000003",
			ParentID: "0000000000000002",
			Name:     "llama_infer.layer.00",
			Start:    10_000,
			End:      20_000,
			Attrs:    map[string]any{"span_kind": cudaotlp.SpanKindLayer},
		},
		{
			TraceID:  traceID,
			SpanID:   "0000000000000004",
			ParentID: "0000000000000003",
			Name:     "cuda.kernel.ServeRMSNorm",
			Start:    10_000,
			End:      18_000,
			Attrs:    map[string]any{"span_kind": cudaotlp.SpanKindKernel},
		},
		// Warp (sm=0, block=0, warp=0) - non-straggler, stacks on kernel track.
		{
			TraceID:  traceID,
			SpanID:   "0000000000000005",
			ParentID: "0000000000000004",
			Name:     "rmsnorm",
			Start:    10_000,
			End:      16_000,
			Attrs: map[string]any{
				"span_kind":         cudaotlp.SpanKindIKETStage,
				"iket_depth":        0,
				"sm_id":             0,
				"block_id":          0,
				"warp_id":           0,
				"is_straggler_warp": false,
			},
		},
		{
			TraceID:  traceID,
			SpanID:   "0000000000000006",
			ParentID: "0000000000000005",
			Name:     "rmsnorm.load_sum_sq",
			Start:    11_000,
			End:      11_000, // zero-duration sub-stage
			Attrs: map[string]any{
				"span_kind":  cudaotlp.SpanKindIKETStage,
				"iket_depth": 1,
				"sm_id":      0,
				"block_id":   0,
				"warp_id":    0,
			},
		},
		// Warp (sm=2, block=1, warp=3) - straggler warp, overlaps with warp 0.
		{
			TraceID:  traceID,
			SpanID:   "0000000000000007",
			ParentID: "0000000000000004",
			Name:     "rmsnorm",
			Start:    10_000,
			End:      18_000,
			Attrs: map[string]any{
				"span_kind":             cudaotlp.SpanKindIKETStage,
				"iket_depth":            0,
				"sm_id":                 2,
				"block_id":              1,
				"warp_id":               3,
				"is_straggler_warp":     true,
				"warp_skew_from_min_ns": int64(2000),
			},
		},
		{
			TraceID:  traceID,
			SpanID:   "0000000000000008",
			ParentID: "0000000000000007",
			Name:     "rmsnorm.scale_pack_store",
			Start:    14_000,
			End:      18_000,
			Attrs: map[string]any{
				"span_kind":  cudaotlp.SpanKindIKETStage,
				"iket_depth": 1,
				"sm_id":      2,
				"block_id":   1,
				"warp_id":    3,
			},
		},
	}

	var buf bytes.Buffer
	if err := cudaotlp.WritePerfetto(&buf, spans); err != nil {
		t.Fatalf("WritePerfetto: %v", err)
	}

	parsed := parsePerfettoWire(t, buf.Bytes())
	if parsed.SliceBegin != len(spans) || parsed.SliceEnd != len(spans) {
		t.Fatalf("SliceBegin=%d SliceEnd=%d, want %d/%d", parsed.SliceBegin, parsed.SliceEnd, len(spans), len(spans))
	}

	wantStragglerPath := "llama_infer.session/llama_infer.step.prefill/llama_infer.layer.00/cuda.kernel.ServeRMSNorm/sm2/cta 1 warp 3 [straggler]"
	foundStraggler := false
	for uuid := range parsed.Tracks {
		if parsed.trackPath(uuid) == wantStragglerPath {
			foundStraggler = true
			if parsed.MaxDepth[uuid] != 2 {
				t.Fatalf("straggler warp track max depth = %d, want 2 (Stage -> Sub-Stage)", parsed.MaxDepth[uuid])
			}
		}
	}
	if !foundStraggler {
		t.Fatalf("missing straggler sub-track %q", wantStragglerPath)
	}
}

func TestWritePerfettoFlowLinks(t *testing.T) {
	traceID := "0102030405060708090a0b0c0d0e0f10"
	prodID := "1000000000000001"
	consID := "1000000000000002"
	spans := []cudaotlp.Span{
		{
			TraceID: traceID,
			SpanID:  prodID,
			Name:    "prefill_attn.q_frag_setup",
			Start:   100,
			End:     200,
			Attrs:   map[string]any{"span_kind": cudaotlp.SpanKindIKETStage, "iket_depth": 1},
		},
		{
			TraceID: traceID,
			SpanID:  consID,
			Name:    "prefill_attn.kv_cp_async_mma",
			Start:   200,
			End:     400,
			Attrs: map[string]any{
				"span_kind":            cudaotlp.SpanKindIKETStage,
				"iket_depth":           1,
				"dag.producer_span_id": prodID,
			},
		},
	}

	var buf bytes.Buffer
	if err := cudaotlp.WritePerfetto(&buf, spans); err != nil {
		t.Fatalf("WritePerfetto: %v", err)
	}
	parsed := parsePerfettoWire(t, buf.Bytes())
	var prodFlows, consFlows []uint64
	for _, ev := range parsed.Events {
		if ev.Type != 1 {
			continue
		}
		switch ev.Name {
		case "prefill_attn.q_frag_setup":
			prodFlows = ev.FlowIDs
		case "prefill_attn.kv_cp_async_mma":
			consFlows = ev.FlowIDs
		}
	}
	if len(prodFlows) != 1 || len(consFlows) != 1 || prodFlows[0] != consFlows[0] {
		t.Fatalf("dag.producer_span_id flows mismatch: prod=%#x cons=%#x", prodFlows, consFlows)
	}
}

func TestWritePerfettoJSONLRoundTrip(t *testing.T) {
	traceID := cudaotlp.DeterministicTraceID("perfetto-jsonl-roundtrip")
	rootID := cudaotlp.DeterministicSpanID("perfetto-jsonl-roundtrip", "root")
	kID := cudaotlp.DeterministicSpanID("perfetto-jsonl-roundtrip", "k")

	orig := []cudaotlp.Span{
		{
			TraceID: traceID,
			SpanID:  rootID,
			Name:    "llama_infer.session",
			Start:   1000,
			End:     5000,
			Attrs: map[string]any{
				"span_kind": cudaotlp.SpanKindCapture,
				"sm_count":  128,
			},
		},
		{
			TraceID:  traceID,
			SpanID:   kID,
			ParentID: rootID,
			Name:     "cuda.kernel.cublaslt.down_gemm",
			Start:    1500,
			End:      4500,
			Attrs: map[string]any{
				"span_kind":               cudaotlp.SpanKindKernel,
				"gemm.achieved_tflops":    42.75,
				"gemm.achieved_dram_gbps": 265.125,
				"gemm.flops":              int64(33554432),
			},
		},
	}

	var jsonl bytes.Buffer
	if err := cudaotlp.WriteSpansJSONL(&jsonl, orig); err != nil {
		t.Fatalf("WriteSpansJSONL: %v", err)
	}
	decoded, err := cudaotlp.ReadSpansJSONL(&jsonl)
	if err != nil {
		t.Fatalf("ReadSpansJSONL: %v", err)
	}

	var pf bytes.Buffer
	if err := cudaotlp.WritePerfetto(&pf, decoded); err != nil {
		t.Fatalf("WritePerfetto(decoded): %v", err)
	}
	parsed := parsePerfettoWire(t, pf.Bytes())
	if parsed.SliceBegin != 2 || parsed.SliceEnd != 2 {
		t.Fatalf("SliceBegin=%d SliceEnd=%d, want 2/2", parsed.SliceBegin, parsed.SliceEnd)
	}
}

type shortWriter struct{ max int }

func (w shortWriter) Write(p []byte) (int, error) {
	if len(p) > w.max {
		return w.max, nil
	}
	return len(p), nil
}

func TestWritePerfettoControls(t *testing.T) {
	validSpan := cudaotlp.Span{
		TraceID: "0102030405060708090a0b0c0d0e0f10",
		SpanID:  "0102030405060708",
		Name:    "valid",
		Start:   100,
		End:     200,
		Attrs:   map[string]any{"span_kind": cudaotlp.SpanKindCapture},
	}

	// 1. Nil writer fails closed.
	if err := cudaotlp.WritePerfetto(nil, []cudaotlp.Span{validSpan}); err == nil || !strings.Contains(err.Error(), "nil writer") {
		t.Fatalf("WritePerfetto(nil, ...) err = %v, want nil writer error", err)
	}

	// 2. Empty batch fails closed with ErrEmptyOTLPBatch.
	var buf bytes.Buffer
	if err := cudaotlp.WritePerfetto(&buf, nil); !errors.Is(err, cudaotlp.ErrEmptyOTLPBatch) {
		t.Fatalf("WritePerfetto(empty) err = %v, want ErrEmptyOTLPBatch", err)
	}

	// 3. Inverted span fails closed with ErrInvertedStageSpan.
	inverted := validSpan
	inverted.Start = 300
	inverted.End = 200
	if err := cudaotlp.WritePerfetto(&buf, []cudaotlp.Span{inverted}); !errors.Is(err, cudaotlp.ErrInvertedStageSpan) {
		t.Fatalf("WritePerfetto(inverted) err = %v, want ErrInvertedStageSpan", err)
	}

	// 4. Non-finite float attribute fails closed.
	nanSpan := validSpan
	nanSpan.Attrs = map[string]any{"gemm.achieved_tflops": math.NaN()}
	if err := cudaotlp.WritePerfetto(&buf, []cudaotlp.Span{nanSpan}); err == nil || !strings.Contains(err.Error(), "non-finite") {
		t.Fatalf("WritePerfetto(NaN attr) err = %v, want non-finite error", err)
	}

	// 5. Non-finite float in event attribute fails closed.
	nanEventSpan := validSpan
	nanEventSpan.Events = []cudaotlp.Event{{Time: 150, Name: "sass_hot", Attrs: map[string]any{"pct": math.Inf(1)}}}
	if err := cudaotlp.WritePerfetto(&buf, []cudaotlp.Span{nanEventSpan}); err == nil || !strings.Contains(err.Error(), "non-finite") {
		t.Fatalf("WritePerfetto(Inf event attr) err = %v, want non-finite error", err)
	}

	// 6. Short writer fails closed with io.ErrShortWrite.
	if err := cudaotlp.WritePerfetto(shortWriter{max: 2}, []cudaotlp.Span{validSpan}); !errors.Is(err, io.ErrShortWrite) {
		t.Fatalf("WritePerfetto(shortWriter) err = %v, want io.ErrShortWrite", err)
	}
}

func TestWritePerfetto16LayerLlamaRoundTrip(t *testing.T) {
	const numLayers = 16
	seed := "llama-3.2-1b-16layer-6level"
	traceID := cudaotlp.DeterministicTraceID(seed)
	sessionID := cudaotlp.DeterministicSpanID(seed, "session")
	stepID := cudaotlp.DeterministicSpanID(seed, "step")

	var spans []cudaotlp.Span
	spans = append(spans,
		cudaotlp.Span{
			TraceID: traceID,
			SpanID:  sessionID,
			Name:    "llama_infer.session",
			Start:   1_000_000,
			End:     1_000_000 + uint64(numLayers+1)*100_000,
			Attrs:   map[string]any{"span_kind": cudaotlp.SpanKindCapture, "model": "Llama-3.2-1B-Instruct"},
		},
		cudaotlp.Span{
			TraceID:  traceID,
			SpanID:   stepID,
			ParentID: sessionID,
			Name:     "serve.step",
			Start:    1_010_000,
			End:      1_000_000 + uint64(numLayers)*100_000 + 90_000,
			Attrs:    map[string]any{"span_kind": cudaotlp.SpanKindStep, "step": 0},
		},
	)

	for layer := 0; layer < numLayers; layer++ {
		layerStart := 1_020_000 + uint64(layer)*100_000
		layerEnd := layerStart + 80_000
		layerID := cudaotlp.DeterministicSpanID(seed, fmt.Sprintf("layer.%02d", layer))
		opID := cudaotlp.DeterministicSpanID(seed, fmt.Sprintf("layer.%02d.op", layer))
		kNormID := cudaotlp.DeterministicSpanID(seed, fmt.Sprintf("layer.%02d.rmsnorm", layer))
		kGemmID := cudaotlp.DeterministicSpanID(seed, fmt.Sprintf("layer.%02d.qkv_gemm", layer))
		stgID := cudaotlp.DeterministicSpanID(seed, fmt.Sprintf("layer.%02d.stg", layer))
		sub1ID := cudaotlp.DeterministicSpanID(seed, fmt.Sprintf("layer.%02d.sub1", layer))
		sub2ID := cudaotlp.DeterministicSpanID(seed, fmt.Sprintf("layer.%02d.sub2", layer))

		spans = append(spans,
			cudaotlp.Span{
				TraceID:  traceID,
				SpanID:   layerID,
				ParentID: stepID,
				Name:     fmt.Sprintf("serve.layer.%02d", layer),
				Start:    layerStart,
				End:      layerEnd,
				Attrs:    map[string]any{"span_kind": cudaotlp.SpanKindLayer, "layer": layer},
			},
			cudaotlp.Span{
				TraceID:  traceID,
				SpanID:   opID,
				ParentID: layerID,
				Name:     "serve.op.qkv_gemm",
				Start:    layerStart + 2_000,
				End:      layerEnd - 2_000,
				Attrs:    map[string]any{"span_kind": "op", "layer": layer},
			},
			cudaotlp.Span{
				TraceID:  traceID,
				SpanID:   kNormID,
				ParentID: opID,
				Name:     "cuda.kernel.ServeRMSNorm",
				Start:    layerStart + 4_000,
				End:      layerStart + 34_000,
				Attrs:    map[string]any{"span_kind": cudaotlp.SpanKindKernel, "layer": layer},
			},
			cudaotlp.Span{
				TraceID:  traceID,
				SpanID:   stgID,
				ParentID: kNormID,
				Name:     "rmsnorm",
				Start:    layerStart + 5_000,
				End:      layerStart + 33_000,
				Attrs: map[string]any{
					"span_kind":             cudaotlp.SpanKindIKETStage,
					"iket_depth":            0,
					"sm_id":                 layer % 8,
					"block_id":              0,
					"warp_id":               0,
					"warp_skew_from_min_ns": int64(64),
				},
			},
			cudaotlp.Span{
				TraceID:  traceID,
				SpanID:   sub1ID,
				ParentID: stgID,
				Name:     "rmsnorm.load_sum_sq",
				Start:    layerStart + 6_000,
				End:      layerStart + 18_000,
				Attrs: map[string]any{
					"span_kind":  cudaotlp.SpanKindIKETStage,
					"iket_depth": 1,
					"sm_id":      layer % 8,
					"block_id":   0,
					"warp_id":    0,
				},
				Events: []cudaotlp.Event{
					{Time: layerStart + 18_000, Name: "dag_flow_out", Attrs: map[string]any{"to_span_id": sub2ID}},
				},
			},
			cudaotlp.Span{
				TraceID:  traceID,
				SpanID:   sub2ID,
				ParentID: stgID,
				Name:     "rmsnorm.scale_pack_store",
				Start:    layerStart + 19_000,
				End:      layerStart + 32_000,
				Attrs: map[string]any{
					"span_kind":               cudaotlp.SpanKindIKETStage,
					"iket_depth":              1,
					"sm_id":                   layer % 8,
					"block_id":                0,
					"warp_id":                 0,
					"pcsamp.top_stall_reason": "stall_long_scoreboard",
				},
				Events: []cudaotlp.Event{
					{Time: layerStart + 19_000, Name: "dag_flow_in", Attrs: map[string]any{"from_span_id": sub1ID}},
				},
			},
			cudaotlp.Span{
				TraceID:  traceID,
				SpanID:   kGemmID,
				ParentID: opID,
				Name:     "cuda.kernel.cublaslt.qkv_gemm",
				Start:    layerStart + 38_000,
				End:      layerEnd - 4_000,
				Attrs: map[string]any{
					"span_kind":               cudaotlp.SpanKindKernel,
					"gemm.achieved_tflops":    19.66,
					"gemm.achieved_dram_gbps": 245.5,
				},
			},
		)
	}

	var jsonlBuf bytes.Buffer
	if err := cudaotlp.WriteSpansJSONL(&jsonlBuf, spans); err != nil {
		t.Fatalf("WriteSpansJSONL: %v", err)
	}
	roundTripSpans, err := cudaotlp.ReadSpansJSONL(&jsonlBuf)
	if err != nil {
		t.Fatalf("ReadSpansJSONL: %v", err)
	}
	if len(roundTripSpans) != len(spans) {
		t.Fatalf("ReadSpansJSONL count = %d, want %d", len(roundTripSpans), len(spans))
	}

	var pfBuf bytes.Buffer
	if err := cudaotlp.WritePerfetto(&pfBuf, roundTripSpans); err != nil {
		t.Fatalf("WritePerfetto: %v", err)
	}
	parsed := parsePerfettoWire(t, pfBuf.Bytes())
	if parsed.SliceBegin != len(spans) || parsed.SliceEnd != len(spans) {
		t.Fatalf("16-layer round-trip SliceBegin=%d SliceEnd=%d, want %d/%d", parsed.SliceBegin, parsed.SliceEnd, len(spans), len(spans))
	}

	if jsonlPath := os.Getenv("CUDAOTLP_PERFETTO_JSONL_IN"); jsonlPath != "" {
		f, err := os.Open(jsonlPath)
		if err != nil {
			t.Fatalf("open %s: %v", jsonlPath, err)
		}
		defer f.Close()
		inSpans, err := cudaotlp.ReadSpansJSONL(f)
		if err != nil {
			t.Fatalf("ReadSpansJSONL(%s): %v", jsonlPath, err)
		}
		var outBuf bytes.Buffer
		if err := cudaotlp.WritePerfetto(&outBuf, inSpans); err != nil {
			t.Fatalf("WritePerfetto(%s): %v", jsonlPath, err)
		}
		fileParsed := parsePerfettoWire(t, outBuf.Bytes())
		if fileParsed.SliceBegin != len(inSpans) || fileParsed.SliceEnd != len(inSpans) {
			t.Fatalf("%s: SliceBegin=%d SliceEnd=%d, want %d/%d", jsonlPath, fileParsed.SliceBegin, fileParsed.SliceEnd, len(inSpans), len(inSpans))
		}
		if outPath := os.Getenv("CUDAOTLP_PERFETTO_PFTRACE_OUT"); outPath != "" {
			if err := os.WriteFile(outPath, outBuf.Bytes(), 0644); err != nil {
				t.Fatalf("write %s: %v", outPath, err)
			}
		}
		t.Logf("converted %s (%d spans) -> %d bytes .pftrace (%d tracks, %d packets, 100%% span preservation)",
			jsonlPath, len(inSpans), outBuf.Len(), len(fileParsed.Tracks), fileParsed.Packets)
	}
}

func ExampleWritePerfetto() {
	traceID := cudaotlp.DeterministicTraceID("example-perfetto-6level")
	sessionID := cudaotlp.DeterministicSpanID("example-perfetto-6level", "session")
	stepID := cudaotlp.DeterministicSpanID("example-perfetto-6level", "step")
	layerID := cudaotlp.DeterministicSpanID("example-perfetto-6level", "layer0")
	kernelID := cudaotlp.DeterministicSpanID("example-perfetto-6level", "rmsnorm")
	stageID := cudaotlp.DeterministicSpanID("example-perfetto-6level", "stage")
	subID := cudaotlp.DeterministicSpanID("example-perfetto-6level", "substage")

	spans := []cudaotlp.Span{
		{TraceID: traceID, SpanID: sessionID, Name: "llama_infer.session", Start: 1000, End: 2000, Attrs: map[string]any{"span_kind": cudaotlp.SpanKindCapture}},
		{TraceID: traceID, SpanID: stepID, ParentID: sessionID, Name: "serve.step", Start: 1100, End: 1900, Attrs: map[string]any{"span_kind": cudaotlp.SpanKindStep}},
		{TraceID: traceID, SpanID: layerID, ParentID: stepID, Name: "serve.layer.00", Start: 1200, End: 1800, Attrs: map[string]any{"span_kind": cudaotlp.SpanKindLayer}},
		{TraceID: traceID, SpanID: kernelID, ParentID: layerID, Name: "cuda.kernel.ServeRMSNorm", Start: 1300, End: 1700, Attrs: map[string]any{"span_kind": cudaotlp.SpanKindKernel}},
		{TraceID: traceID, SpanID: stageID, ParentID: kernelID, Name: "rmsnorm", Start: 1320, End: 1680, Attrs: map[string]any{"span_kind": cudaotlp.SpanKindIKETStage, "iket_depth": 0, "sm_id": 0, "warp_id": 0}},
		{TraceID: traceID, SpanID: subID, ParentID: stageID, Name: "rmsnorm.block_reduce", Start: 1400, End: 1600, Attrs: map[string]any{"span_kind": cudaotlp.SpanKindIKETStage, "iket_depth": 1, "sm_id": 0, "warp_id": 0}},
	}

	var pf bytes.Buffer
	err := cudaotlp.WritePerfetto(&pf, spans)
	summary, sumErr := iket.SummarizePerfettoTrace(&pf)
	fmt.Printf("err=%v sum_err=%v has_kernel=%v\n",
		err,
		sumErr,
		strings.Contains(summary, "llama_infer.session/serve.step/serve.layer.00/cuda.kernel.ServeRMSNorm\tslice_begin=3 slice_end=3"),
	)
	// Output:
	// err=<nil> sum_err=<nil> has_kernel=true
}
