package disagg

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// deterministicEngine computes a KV cache that depends on every prompt token
// and decodes continuation tokens that depend on every byte of the received KV
// payload and the previous token. It serves as both the colocated reference
// oracle and the worker engine in tests.
type deterministicEngine struct {
	numLayers    int
	numKVHeads   int
	headDim      int
	bytesPerElem int
	dtype        string

	prefillDelay time.Duration
	decodeDelay  time.Duration

	prefillCalls atomic.Int64
	decodeCalls  atomic.Int64
	onPrefill    func(ctx context.Context, req Request) error
	onDecode     func(ctx context.Context, bundle KVBundle) error
}

func newDeterministicEngine() *deterministicEngine {
	return &deterministicEngine{
		numLayers:    4,
		numKVHeads:   2,
		headDim:      8,
		bytesPerElem: 2,
		dtype:        "bf16",
	}
}

func (e *deterministicEngine) Prefill(ctx context.Context, req Request) (KVBundle, error) {
	e.prefillCalls.Add(1)
	if e.onPrefill != nil {
		if err := e.onPrefill(ctx, req); err != nil {
			return KVBundle{}, err
		}
	}
	if e.prefillDelay > 0 {
		select {
		case <-time.After(e.prefillDelay):
		case <-ctx.Done():
			return KVBundle{}, ctx.Err()
		}
	}
	geom := KVGeometry{
		NumLayers:    e.numLayers,
		NumKVHeads:   e.numKVHeads,
		HeadDim:      e.headDim,
		NumTokens:    len(req.PromptTokens),
		BytesPerElem: e.bytesPerElem,
		DType:        e.dtype,
	}
	n, err := geom.ExpectedBytes()
	if err != nil {
		return KVBundle{}, err
	}
	data := make([]byte, n)
	var state uint64 = 0x9e3779b97f4a7c15
	for i, tok := range req.PromptTokens {
		state ^= uint64(uint32(tok)) + uint64(i+1)*0x517cc1b727220a95
		state = (state << 13) | (state >> 51)
		state *= 0x2545f4914f6cdd1d
	}
	for i := 0; i < len(data); i++ {
		state ^= state >> 12
		state ^= state << 25
		state ^= state >> 27
		data[i] = byte((state * 0x2545f4914f6cdd1d) >> 56)
	}
	sum := ChecksumKV(data)
	first := int32((sum ^ uint32(len(req.PromptTokens)*131)) % 32000)
	return KVBundle{
		RequestID:    req.ID,
		PromptTokens: slices.Clone(req.PromptTokens),
		FirstToken:   first,
		Geometry:     geom,
		Data:         data,
		Checksum:     sum,
	}, nil
}

func (e *deterministicEngine) Decode(ctx context.Context, bundle KVBundle, maxTokens int, emit func(int32) error) error {
	e.decodeCalls.Add(1)
	if e.onDecode != nil {
		if err := e.onDecode(ctx, bundle); err != nil {
			return err
		}
	}
	// Mix every byte of bundle.Data so any silent KV corruption changes tokens.
	var kvMix uint64 = 0xcbf29ce484222325
	for _, b := range bundle.Data {
		kvMix ^= uint64(b)
		kvMix *= 0x100000001b3
	}
	cur := bundle.FirstToken
	for step := 0; step < maxTokens; step++ {
		if e.decodeDelay > 0 {
			select {
			case <-time.After(e.decodeDelay):
			case <-ctx.Done():
				return ctx.Err()
			}
		}
		kvMix ^= uint64(uint32(cur)) + uint64(step+1)*0x9e3779b97f4a7c15
		kvMix *= 0x100000001b3
		cur = int32((kvMix >> 33) % 32000)
		if err := emit(cur); err != nil {
			return err
		}
	}
	return nil
}

func colocatedReference(t *testing.T, eng *deterministicEngine, req Request) (tokens []int32, checksum uint32, kvBytes int64) {
	t.Helper()
	b, err := eng.Prefill(context.Background(), req)
	if err != nil {
		t.Fatalf("reference Prefill(%s): %v", req.ID, err)
	}
	tokens = append(tokens, b.FirstToken)
	if err := eng.Decode(context.Background(), b, req.MaxTokens-1, func(tok int32) error {
		tokens = append(tokens, tok)
		return nil
	}); err != nil {
		t.Fatalf("reference Decode(%s): %v", req.ID, err)
	}
	return tokens, b.Checksum, int64(len(b.Data))
}

func TestKVGeometryExpectedBytes(t *testing.T) {
	tests := []struct {
		name    string
		geom    KVGeometry
		want    int64
		wantErr error
	}{
		{
			name: "bf16 small",
			geom: KVGeometry{NumLayers: 4, NumKVHeads: 8, HeadDim: 64, NumTokens: 16, BytesPerElem: 2, DType: "bf16"},
			want: 2 * 4 * 8 * 64 * 16 * 2,
		},
		{
			name: "fp8 single token",
			geom: KVGeometry{NumLayers: 32, NumKVHeads: 8, HeadDim: 128, NumTokens: 1, BytesPerElem: 1, DType: "fp8"},
			want: 2 * 32 * 8 * 128 * 1 * 1,
		},
		{
			name:    "zero layers",
			geom:    KVGeometry{NumLayers: 0, NumKVHeads: 8, HeadDim: 64, NumTokens: 1, BytesPerElem: 2, DType: "bf16"},
			wantErr: ErrInvalidGeometry,
		},
		{
			name:    "negative heads",
			geom:    KVGeometry{NumLayers: 1, NumKVHeads: -2, HeadDim: 64, NumTokens: 1, BytesPerElem: 2, DType: "bf16"},
			wantErr: ErrInvalidGeometry,
		},
		{
			name:    "zero head dim",
			geom:    KVGeometry{NumLayers: 1, NumKVHeads: 2, HeadDim: 0, NumTokens: 1, BytesPerElem: 2, DType: "bf16"},
			wantErr: ErrInvalidGeometry,
		},
		{
			name:    "zero tokens",
			geom:    KVGeometry{NumLayers: 1, NumKVHeads: 2, HeadDim: 64, NumTokens: 0, BytesPerElem: 2, DType: "bf16"},
			wantErr: ErrInvalidGeometry,
		},
		{
			name:    "zero bytes per elem",
			geom:    KVGeometry{NumLayers: 1, NumKVHeads: 2, HeadDim: 64, NumTokens: 1, BytesPerElem: 0, DType: "bf16"},
			wantErr: ErrInvalidGeometry,
		},
		{
			name:    "empty dtype",
			geom:    KVGeometry{NumLayers: 1, NumKVHeads: 2, HeadDim: 64, NumTokens: 1, BytesPerElem: 2, DType: ""},
			wantErr: ErrInvalidGeometry,
		},
		{
			name: "int64 overflow",
			geom: KVGeometry{
				NumLayers:    1 << 20,
				NumKVHeads:   1 << 20,
				HeadDim:      1 << 20,
				NumTokens:    1 << 10,
				BytesPerElem: 2,
				DType:        "bf16",
			},
			wantErr: ErrInvalidGeometry,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := tc.geom.ExpectedBytes()
			if tc.wantErr != nil {
				if !errors.Is(err, tc.wantErr) {
					t.Fatalf("ExpectedBytes() err = %v, want %v", err, tc.wantErr)
				}
				if verr := tc.geom.Validate(); !errors.Is(verr, tc.wantErr) {
					t.Fatalf("Validate() err = %v, want %v", verr, tc.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatalf("ExpectedBytes() unexpected error: %v", err)
			}
			if got != tc.want {
				t.Fatalf("ExpectedBytes() = %d, want %d", got, tc.want)
			}
		})
	}
}

func sampleBundle(t *testing.T, id string, prompt []int32) KVBundle {
	t.Helper()
	eng := newDeterministicEngine()
	b, err := eng.Prefill(context.Background(), Request{ID: id, PromptTokens: prompt, MaxTokens: 4})
	if err != nil {
		t.Fatalf("sampleBundle Prefill: %v", err)
	}
	return b
}

func TestKVFrameRoundTripAndCorruption(t *testing.T) {
	in := sampleBundle(t, "rt-1", []int32{11, 22, 33, 44, 55})
	var buf bytes.Buffer
	if err := WriteKVFrame(&buf, in, int64(len(in.Data))); err != nil {
		t.Fatalf("WriteKVFrame exact maxBytes: %v", err)
	}
	raw := bytes.Clone(buf.Bytes())

	out, err := ReadKVFrame(bytes.NewReader(raw), int64(len(in.Data)))
	if err != nil {
		t.Fatalf("ReadKVFrame: %v", err)
	}
	if out.RequestID != in.RequestID || out.FirstToken != in.FirstToken || out.Geometry != in.Geometry ||
		out.Checksum != in.Checksum || !slices.Equal(out.PromptTokens, in.PromptTokens) || !bytes.Equal(out.Data, in.Data) {
		t.Fatalf("round-trip mismatch:\ngot  %+v\nwant %+v", out, in)
	}

	// Flip 1 bit at start, middle, and end of KV payload: every flip must fail with ErrCorruptKV.
	metaLen := int(binary.BigEndian.Uint32(raw[8:12]))
	payloadStart := frameHeaderSize + metaLen
	for _, pos := range []struct {
		name string
		idx  int
	}{
		{"first_byte", payloadStart},
		{"middle_byte", payloadStart + len(in.Data)/2},
		{"last_byte", len(raw) - 1},
	} {
		t.Run("flip_"+pos.name, func(t *testing.T) {
			mut := bytes.Clone(raw)
			mut[pos.idx] ^= 0x01
			if _, err := ReadKVFrame(bytes.NewReader(mut), DefaultMaxKVBytes); !errors.Is(err, ErrCorruptKV) {
				t.Fatalf("ReadKVFrame(flipped %s) err = %v, want ErrCorruptKV", pos.name, err)
			}
		})
	}
}

// failAfterHeaderReader panics/errors if ReadKVFrame tries to read beyond the
// 24-byte header when rejecting an oversized frame before allocation.
type failAfterHeaderReader struct {
	hdr  []byte
	off  int
	read bool
}

func (r *failAfterHeaderReader) Read(p []byte) (int, error) {
	if r.off >= len(r.hdr) {
		r.read = true
		return 0, errors.New("unexpected read past header")
	}
	n := copy(p, r.hdr[r.off:])
	r.off += n
	return n, nil
}

func TestKVFrameValidationAndBoundsBeforeAlloc(t *testing.T) {
	in := sampleBundle(t, "val-1", []int32{1, 2, 3})
	var buf bytes.Buffer
	if err := WriteKVFrame(&buf, in, DefaultMaxKVBytes); err != nil {
		t.Fatalf("WriteKVFrame: %v", err)
	}
	validRaw := buf.Bytes()

	t.Run("oversized_data_rejected_before_alloc", func(t *testing.T) {
		hdr := bytes.Clone(validRaw[:frameHeaderSize])
		// Claim 1 PiB payload: must be rejected before allocation or reading body.
		binary.BigEndian.PutUint64(hdr[12:20], 1<<50)
		fr := &failAfterHeaderReader{hdr: hdr}
		if _, err := ReadKVFrame(fr, DefaultMaxKVBytes); !errors.Is(err, ErrFrameTooLarge) {
			t.Fatalf("ReadKVFrame(1PiB) err = %v, want ErrFrameTooLarge", err)
		}
		if fr.read {
			t.Fatal("ReadKVFrame read past header on oversized DataLen")
		}
	})

	t.Run("oversized_meta_rejected_before_alloc", func(t *testing.T) {
		hdr := bytes.Clone(validRaw[:frameHeaderSize])
		binary.BigEndian.PutUint32(hdr[8:12], maxMetaBytes+1)
		fr := &failAfterHeaderReader{hdr: hdr}
		if _, err := ReadKVFrame(fr, DefaultMaxKVBytes); !errors.Is(err, ErrFrameTooLarge) {
			t.Fatalf("ReadKVFrame(oversized meta) err = %v, want ErrFrameTooLarge", err)
		}
		if fr.read {
			t.Fatal("ReadKVFrame read past header on oversized metaLen")
		}
	})

	t.Run("bad_magic", func(t *testing.T) {
		mut := bytes.Clone(validRaw)
		mut[0] = 'X'
		if _, err := ReadKVFrame(bytes.NewReader(mut), DefaultMaxKVBytes); !errors.Is(err, ErrInvalidFrame) {
			t.Fatalf("bad magic err = %v, want ErrInvalidFrame", err)
		}
	})

	t.Run("unsupported_version", func(t *testing.T) {
		mut := bytes.Clone(validRaw)
		binary.BigEndian.PutUint16(mut[4:6], FrameVersion+1)
		if _, err := ReadKVFrame(bytes.NewReader(mut), DefaultMaxKVBytes); !errors.Is(err, ErrUnsupportedVersion) {
			t.Fatalf("bad version err = %v, want ErrUnsupportedVersion", err)
		}
	})

	t.Run("nonzero_flags", func(t *testing.T) {
		mut := bytes.Clone(validRaw)
		binary.BigEndian.PutUint16(mut[6:8], 1)
		if _, err := ReadKVFrame(bytes.NewReader(mut), DefaultMaxKVBytes); !errors.Is(err, ErrInvalidFrame) {
			t.Fatalf("non-zero flags err = %v, want ErrInvalidFrame", err)
		}
	})

	t.Run("geometry_mismatch_rejected_before_payload_read", func(t *testing.T) {
		mut := bytes.Clone(validRaw)
		// Reduce claimed data length by 16 bytes without changing geometry.
		binary.BigEndian.PutUint64(mut[12:20], uint64(len(in.Data)-16))
		if _, err := ReadKVFrame(bytes.NewReader(mut[:frameHeaderSize+int(binary.BigEndian.Uint32(mut[8:12]))]), DefaultMaxKVBytes); !errors.Is(err, ErrGeometryMismatch) {
			t.Fatalf("geometry mismatch err = %v, want ErrGeometryMismatch", err)
		}
	})

	t.Run("trailing_metadata_bytes", func(t *testing.T) {
		metaLen := binary.BigEndian.Uint32(validRaw[8:12])
		var out bytes.Buffer
		hdr := bytes.Clone(validRaw[:frameHeaderSize])
		binary.BigEndian.PutUint32(hdr[8:12], metaLen+4)
		out.Write(hdr)
		out.Write(validRaw[frameHeaderSize : frameHeaderSize+metaLen])
		out.Write([]byte{1, 2, 3, 4}) // trailing garbage inside metadata
		out.Write(validRaw[frameHeaderSize+metaLen:])
		if _, err := ReadKVFrame(&out, DefaultMaxKVBytes); !errors.Is(err, ErrInvalidFrame) {
			t.Fatalf("trailing metadata err = %v, want ErrInvalidFrame", err)
		}
	})

	t.Run("write_rejects_mismatched_length_and_checksum", func(t *testing.T) {
		badLen := in
		badLen.Data = in.Data[:len(in.Data)-1]
		if err := WriteKVFrame(io.Discard, badLen, DefaultMaxKVBytes); !errors.Is(err, ErrGeometryMismatch) {
			t.Fatalf("WriteKVFrame(short data) err = %v, want ErrGeometryMismatch", err)
		}

		badSum := in
		badSum.Checksum = in.Checksum ^ 0xffffffff
		if err := WriteKVFrame(io.Discard, badSum, DefaultMaxKVBytes); !errors.Is(err, ErrCorruptKV) {
			t.Fatalf("WriteKVFrame(bad checksum) err = %v, want ErrCorruptKV", err)
		}

		if err := WriteKVFrame(io.Discard, in, int64(len(in.Data))-1); !errors.Is(err, ErrFrameTooLarge) {
			t.Fatalf("WriteKVFrame(maxBytes too small) err = %v, want ErrFrameTooLarge", err)
		}

		if err := WriteKVFrame(io.Discard, in, 0); !errors.Is(err, ErrFrameTooLarge) {
			t.Fatalf("WriteKVFrame(maxBytes=0) err = %v, want ErrFrameTooLarge", err)
		}
	})

	t.Run("truncated_payload", func(t *testing.T) {
		if _, err := ReadKVFrame(bytes.NewReader(validRaw[:len(validRaw)-1]), DefaultMaxKVBytes); !errors.Is(err, io.ErrUnexpectedEOF) {
			t.Fatalf("truncated payload err = %v, want ErrUnexpectedEOF", err)
		}
	})

	t.Run("overflow_mul_helper", func(t *testing.T) {
		if _, ok := mulInt64Checked(math.MaxInt64, 2); ok {
			t.Fatal("mulInt64Checked(MaxInt64, 2) did not overflow")
		}
	})
}

func TestLoopbackTransportTCPAndUnix(t *testing.T) {
	for _, netKind := range []string{"tcp", "unix"} {
		t.Run(netKind, func(t *testing.T) {
			addr := "127.0.0.1:0"
			if netKind == "unix" {
				// Use a short directory under /tmp to stay under macOS's
				// 104-byte sockaddr_un sun_path limit.
				sockDir, err := os.MkdirTemp("/tmp", "disagg-sock-")
				if err != nil {
					t.Fatalf("MkdirTemp: %v", err)
				}
				t.Cleanup(func() { _ = os.RemoveAll(sockDir) })
				addr = filepath.Join(sockDir, "kv.sock")
			}
			srv, err := NewLoopbackTransport(LoopbackTransportConfig{
				Network:     netKind,
				Addr:        addr,
				MaxInFlight: 2,
			})
			if err != nil {
				t.Fatalf("NewLoopbackTransport(%s): %v", netKind, err)
			}
			defer srv.Close()

			cli, err := NewLoopbackTransport(LoopbackTransportConfig{
				Network:  netKind,
				DialOnly: true,
			})
			if err != nil {
				t.Fatalf("NewLoopbackTransport(client %s): %v", netKind, err)
			}
			defer cli.Close()

			var active, peak atomic.Int32
			got := make(chan KVBundle, 6)
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()

			serveErr := make(chan error, 1)
			go func() {
				serveErr <- srv.Serve(ctx, func(_ context.Context, b KVBundle) error {
					cur := active.Add(1)
					for {
						p := peak.Load()
						if cur <= p || peak.CompareAndSwap(p, cur) {
							break
						}
					}
					time.Sleep(15 * time.Millisecond)
					active.Add(-1)
					got <- b
					return nil
				})
			}()

			var wg sync.WaitGroup
			for i := range 6 {
				wg.Add(1)
				go func(idx int) {
					defer wg.Done()
					b := sampleBundle(t, fmt.Sprintf("tr-%s-%d", netKind, idx), []int32{int32(idx + 1), 9, 10})
					if err := cli.Send(ctx, srv.Addr(), b); err != nil {
						t.Errorf("Send(%d): %v", idx, err)
					}
				}(i)
			}
			wg.Wait()
			close(got)

			count := 0
			for range got {
				count++
			}
			if count != 6 {
				t.Fatalf("received %d bundles, want 6", count)
			}
			if p := peak.Load(); p > 2 {
				t.Fatalf("peak concurrent handlers = %d, want <= MaxInFlight (2)", p)
			}

			cancel()
			if err := <-serveErr; err != nil && !errors.Is(err, context.Canceled) {
				t.Fatalf("Serve exit error: %v", err)
			}
		})
	}

	t.Run("refuses_non_loopback_tcp", func(t *testing.T) {
		if _, err := NewLoopbackTransport(LoopbackTransportConfig{Network: "tcp", Addr: "192.0.2.1:9999"}); err == nil {
			t.Fatal("NewLoopbackTransport allowed non-loopback listen address")
		}
		cli, err := NewLoopbackTransport(LoopbackTransportConfig{Network: "tcp", DialOnly: true})
		if err != nil {
			t.Fatalf("NewLoopbackTransport(dial only): %v", err)
		}
		defer cli.Close()
		b := sampleBundle(t, "nonloop", []int32{1, 2})
		if err := cli.Send(context.Background(), "192.0.2.1:9999", b); err == nil {
			t.Fatal("Send allowed non-loopback destination")
		}
	})
}

func TestRouterSchedulingDrainAndReservationExpiry(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	// Spin up 2 prefill workers and 2 decode workers.
	pEng0 := newDeterministicEngine()
	pEng1 := newDeterministicEngine()
	dEng0 := newDeterministicEngine()
	dEng1 := newDeterministicEngine()

	pw0, err := NewPrefillWorker(PrefillWorkerConfig{ID: "p-0", Engine: pEng0})
	if err != nil {
		t.Fatal(err)
	}
	defer pw0.Close()
	pw1, err := NewPrefillWorker(PrefillWorkerConfig{ID: "p-1", Engine: pEng1})
	if err != nil {
		t.Fatal(err)
	}
	defer pw1.Close()

	dw0, err := NewDecodeWorker(DecodeWorkerConfig{ID: "d-0", Engine: dEng0, MaxActive: 2, ReservationTTL: 5 * time.Second})
	if err != nil {
		t.Fatal(err)
	}
	dw0.Start(ctx)
	defer dw0.Close()
	dw1, err := NewDecodeWorker(DecodeWorkerConfig{ID: "d-1", Engine: dEng1, MaxActive: 4, ReservationTTL: 5 * time.Second})
	if err != nil {
		t.Fatal(err)
	}
	dw1.Start(ctx)
	defer dw1.Close()

	pSrv0 := httptest.NewServer(pw0.Handler())
	defer pSrv0.Close()
	pSrv1 := httptest.NewServer(pw1.Handler())
	defer pSrv1.Close()
	dSrv0 := httptest.NewServer(dw0.Handler())
	defer dSrv0.Close()
	dSrv1 := httptest.NewServer(dw1.Handler())
	defer dSrv1.Close()

	router := NewRouter(RouterConfig{HTTPClient: pSrv0.Client()})
	for _, info := range []WorkerInfo{
		{ID: "p-0", ControlAddr: pSrv0.URL, Role: RolePrefill, MaxActive: 4},
		{ID: "p-1", ControlAddr: pSrv1.URL, Role: RolePrefill, MaxActive: 4},
		{ID: "d-0", ControlAddr: dSrv0.URL, KVAddr: dw0.KVAddr(), Role: RoleDecode, MaxActive: 2},
		{ID: "d-1", ControlAddr: dSrv1.URL, KVAddr: dw1.KVAddr(), Role: RoleDecode, MaxActive: 4},
	} {
		if err := router.RegisterWorker(info); err != nil {
			t.Fatalf("RegisterWorker(%s): %v", info.ID, err)
		}
	}

	// 1. Decode scheduling picks d-1 (4 free slots > d-0's 2 free slots).
	// Prefill picks p-0 on tie-break (p-0 < p-1).
	sharedPrefix := []int32{101, 102, 103, 104, 105, 106}
	res1, err := router.Generate(ctx, Request{ID: "sched-1", PromptTokens: sharedPrefix, MaxTokens: 5})
	if err != nil {
		t.Fatalf("Generate(sched-1): %v", err)
	}
	if res1.PrefillWorkerID != "p-0" {
		t.Fatalf("sched-1 PrefillWorkerID = %q, want p-0", res1.PrefillWorkerID)
	}
	if res1.DecodeWorkerID != "d-1" {
		t.Fatalf("sched-1 DecodeWorkerID = %q, want d-1 (most free slots)", res1.DecodeWorkerID)
	}

	// 2. Prefix affinity: follow-up sharing prefix still routes to p-0 even if
	// p-0 and p-1 are both idle, while streaming SSE produces identical tokens
	// to the colocated reference oracle.
	followPrompt := append(slices.Clone(sharedPrefix), 201, 202)
	var streamed []int32
	res2, err := router.GenerateStream(ctx, Request{ID: "sched-2", PromptTokens: followPrompt, MaxTokens: 6}, func(tok int32) error {
		streamed = append(streamed, tok)
		return nil
	})
	if err != nil {
		t.Fatalf("GenerateStream(sched-2): %v", err)
	}
	if res2.PrefillWorkerID != "p-0" {
		t.Fatalf("prefix-affinity PrefillWorkerID = %q, want p-0", res2.PrefillWorkerID)
	}
	wantToks, wantSum, wantBytes := colocatedReference(t, newDeterministicEngine(), Request{ID: "sched-2", PromptTokens: followPrompt, MaxTokens: 6})
	if !slices.Equal(streamed, wantToks) || !slices.Equal(res2.Tokens, wantToks) {
		t.Fatalf("SSE stream tokens = %v, want %v", streamed, wantToks)
	}
	if res2.Checksum != wantSum || res2.TransferBytes != wantBytes {
		t.Fatalf("handoff metadata = (sum=%#x, bytes=%d), want (sum=%#x, bytes=%d)", res2.Checksum, res2.TransferBytes, wantSum, wantBytes)
	}

	// 3. Graceful DrainWorker(p-0): in-flight request completes while new
	// admission routes to p-1.
	inFlightEntered := make(chan struct{})
	inFlightRelease := make(chan struct{})
	pEng0.onPrefill = func(ctx context.Context, req Request) error {
		if req.ID == "drain-inflight" {
			close(inFlightEntered)
			select {
			case <-inFlightRelease:
			case <-ctx.Done():
				return ctx.Err()
			}
		}
		return nil
	}

	inflightDone := make(chan error, 1)
	go func() {
		_, err := router.Generate(ctx, Request{ID: "drain-inflight", PromptTokens: sharedPrefix, MaxTokens: 3})
		inflightDone <- err
	}()
	<-inFlightEntered

	if err := router.DrainWorker("p-0"); err != nil {
		t.Fatalf("DrainWorker(p-0): %v", err)
	}

	// New request sharing p-0's prefix must bypass draining p-0 and run on p-1.
	res3, err := router.Generate(ctx, Request{ID: "drain-reroute", PromptTokens: sharedPrefix, MaxTokens: 3})
	if err != nil {
		t.Fatalf("Generate(drain-reroute): %v", err)
	}
	if res3.PrefillWorkerID != "p-1" {
		t.Fatalf("draining p-0 still received request: PrefillWorkerID = %q, want p-1", res3.PrefillWorkerID)
	}

	close(inFlightRelease)
	if err := <-inflightDone; err != nil {
		t.Fatalf("in-flight request during drain failed: %v", err)
	}
	waitCtx, waitCancel := context.WithTimeout(ctx, 2*time.Second)
	defer waitCancel()
	if err := router.WaitDrained(waitCtx, "p-0"); err != nil {
		t.Fatalf("WaitDrained(p-0): %v", err)
	}
	if st := router.Stats(); st.ActivePrefill != 0 || st.ActiveDecode != 0 {
		t.Fatalf("router active counts after drain = (%d, %d), want (0, 0)", st.ActivePrefill, st.ActiveDecode)
	}

	// 4. Reservation TTL auto-expiry releases unused decode slot.
	expDW, err := NewDecodeWorker(DecodeWorkerConfig{
		ID:             "d-expire",
		Engine:         newDeterministicEngine(),
		MaxActive:      1,
		ReservationTTL: 40 * time.Millisecond,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer expDW.Close()
	if err := expDW.Reserve("orphan-1"); err != nil {
		t.Fatalf("Reserve(orphan-1): %v", err)
	}
	if err := expDW.Reserve("orphan-2"); !errors.Is(err, ErrDecodeCapacity) {
		t.Fatalf("Reserve(orphan-2) err = %v, want ErrDecodeCapacity", err)
	}
	deadline := time.Now().Add(time.Second)
	for expDW.Status().Active > 0 && time.Now().Before(deadline) {
		time.Sleep(10 * time.Millisecond)
	}
	if st := expDW.Status(); st.Active != 0 || st.ExpiredReservations != 1 {
		t.Fatalf("after TTL expiry status = %+v, want Active=0 ExpiredReservations=1", st)
	}
}

func TestRouterPlantedMutantsInProcess(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	// Mutant 1: Skipping KV handoff (prefill returns success without transferring KV).
	t.Run("mutant_skip_kv_handoff", func(t *testing.T) {
		noopTr := &noopSendTransport{}
		pEng := newDeterministicEngine()
		dEng := newDeterministicEngine()

		pw, err := NewPrefillWorker(PrefillWorkerConfig{ID: "p-mutant", Engine: pEng, Transport: noopTr})
		if err != nil {
			t.Fatal(err)
		}
		defer pw.Close()
		dw, err := NewDecodeWorker(DecodeWorkerConfig{ID: "d-ok", Engine: dEng, MaxActive: 1, ReservationTTL: 100 * time.Millisecond})
		if err != nil {
			t.Fatal(err)
		}
		dw.Start(ctx)
		defer dw.Close()

		pSrv := httptest.NewServer(pw.Handler())
		defer pSrv.Close()
		dSrv := httptest.NewServer(dw.Handler())
		defer dSrv.Close()

		router := NewRouter(RouterConfig{HTTPClient: pSrv.Client()})
		if err := router.RegisterWorker(WorkerInfo{ID: "p-mutant", ControlAddr: pSrv.URL, Role: RolePrefill}); err != nil {
			t.Fatal(err)
		}
		if err := router.RegisterWorker(WorkerInfo{ID: "d-ok", ControlAddr: dSrv.URL, KVAddr: dw.KVAddr(), Role: RoleDecode, MaxActive: 1}); err != nil {
			t.Fatal(err)
		}

		reqCtx, reqCancel := context.WithTimeout(ctx, 150*time.Millisecond)
		defer reqCancel()
		if _, err := router.Generate(reqCtx, Request{ID: "skip-kv", PromptTokens: []int32{1, 2, 3}, MaxTokens: 4}); err == nil {
			t.Fatal("mutant that skipped KV handoff unexpectedly succeeded")
		}
		if dEng.decodeCalls.Load() != 0 {
			t.Fatalf("decode engine ran %d times without KV handoff, want 0", dEng.decodeCalls.Load())
		}
		if st := dw.Status(); st.Active != 0 {
			t.Fatalf("decode slot leaked after skipped KV handoff: Active = %d, want 0", st.Active)
		}
	})

	// Mutant 2: Role-swap misrouting (registering a decode worker's control URL as prefill).
	t.Run("mutant_role_misroute", func(t *testing.T) {
		dw, err := NewDecodeWorker(DecodeWorkerConfig{ID: "d-only", Engine: newDeterministicEngine(), MaxActive: 2})
		if err != nil {
			t.Fatal(err)
		}
		dw.Start(ctx)
		defer dw.Close()
		dSrv := httptest.NewServer(dw.Handler())
		defer dSrv.Close()

		router := NewRouter(RouterConfig{HTTPClient: dSrv.Client()})
		// Planted mutant: register the decode server under RolePrefill.
		if err := router.RegisterWorker(WorkerInfo{ID: "wrong-role-p", ControlAddr: dSrv.URL, Role: RolePrefill}); err != nil {
			t.Fatal(err)
		}
		if err := router.RegisterWorker(WorkerInfo{ID: "d-only", ControlAddr: dSrv.URL, KVAddr: dw.KVAddr(), Role: RoleDecode, MaxActive: 2}); err != nil {
			t.Fatal(err)
		}

		_, err = router.Generate(ctx, Request{ID: "role-bad", PromptTokens: []int32{4, 5}, MaxTokens: 3})
		if !errors.Is(err, ErrRoleMismatch) {
			t.Fatalf("role-misroute mutant err = %v, want ErrRoleMismatch", err)
		}
		if st := dw.Status(); st.Active != 0 {
			t.Fatalf("decode slot leaked on ErrRoleMismatch: Active = %d, want 0", st.Active)
		}
	})
}

type noopSendTransport struct{}

func (*noopSendTransport) Send(context.Context, string, KVBundle) error { return nil }
func (*noopSendTransport) Serve(context.Context, func(context.Context, KVBundle) error) error {
	return nil
}
func (*noopSendTransport) Addr() string { return "" }
func (*noopSendTransport) Close() error { return nil }
