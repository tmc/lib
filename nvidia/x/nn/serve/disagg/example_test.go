package disagg_test

import (
	"bytes"
	"context"
	"encoding/binary"
	"fmt"
	"net/http/httptest"

	"github.com/tmc/lib/nvidia/x/nn/serve/disagg"
)

type exampleEngine struct{}

func (exampleEngine) Prefill(_ context.Context, req disagg.Request) (disagg.KVBundle, error) {
	geom := disagg.KVGeometry{
		NumLayers:    2,
		NumKVHeads:   2,
		HeadDim:      4,
		NumTokens:    len(req.PromptTokens),
		BytesPerElem: 2,
		DType:        "bf16",
	}
	n, err := geom.ExpectedBytes()
	if err != nil {
		return disagg.KVBundle{}, err
	}
	data := make([]byte, n)
	var acc uint32 = 17
	for _, tok := range req.PromptTokens {
		acc = acc*31 + uint32(tok)
	}
	for i := 0; i < len(data); i += 4 {
		binary.LittleEndian.PutUint32(data[i:], acc+uint32(i))
	}
	return disagg.KVBundle{
		RequestID:    req.ID,
		PromptTokens: req.PromptTokens,
		FirstToken:   int32(acc%1000) + 1,
		Geometry:     geom,
		Data:         data,
		Checksum:     disagg.ChecksumKV(data),
	}, nil
}

func (exampleEngine) Decode(_ context.Context, bundle disagg.KVBundle, maxTokens int, emit func(int32) error) error {
	tok := bundle.FirstToken
	seed := int32(bundle.Checksum % 97)
	for i := 0; i < maxTokens; i++ {
		tok = ((tok+seed+int32(i+1))%1000 + 1000) % 1000
		if err := emit(tok); err != nil {
			return err
		}
	}
	return nil
}

func Example() {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	eng := exampleEngine{}

	pw, err := disagg.NewPrefillWorker(disagg.PrefillWorkerConfig{ID: "prefill-0", Engine: eng})
	if err != nil {
		panic(err)
	}
	defer pw.Close()
	pSrv := httptest.NewServer(pw.Handler())
	defer pSrv.Close()

	dw, err := disagg.NewDecodeWorker(disagg.DecodeWorkerConfig{ID: "decode-0", Engine: eng, MaxActive: 4})
	if err != nil {
		panic(err)
	}
	dw.Start(ctx)
	defer dw.Close()
	dSrv := httptest.NewServer(dw.Handler())
	defer dSrv.Close()

	router := disagg.NewRouter(disagg.RouterConfig{HTTPClient: pSrv.Client()})
	if err := router.RegisterWorker(disagg.WorkerInfo{
		ID: "prefill-0", ControlAddr: pSrv.URL, Role: disagg.RolePrefill, MaxActive: 4,
	}); err != nil {
		panic(err)
	}
	if err := router.RegisterWorker(disagg.WorkerInfo{
		ID: "decode-0", ControlAddr: dSrv.URL, KVAddr: dw.KVAddr(), Role: disagg.RoleDecode, MaxActive: 4,
	}); err != nil {
		panic(err)
	}

	res, err := router.Generate(ctx, disagg.Request{
		ID:           "ex-1",
		PromptTokens: []int32{10, 20, 30, 40},
		MaxTokens:    4,
	})
	if err != nil {
		panic(err)
	}
	fmt.Println(res.RequestID, res.PrefillWorkerID, res.DecodeWorkerID, len(res.Tokens), res.TransferBytes)
	// Output:
	// ex-1 prefill-0 decode-0 4 256
}

func ExampleWriteKVFrame() {
	geom := disagg.KVGeometry{
		NumLayers:    2,
		NumKVHeads:   4,
		HeadDim:      8,
		NumTokens:    3,
		BytesPerElem: 2,
		DType:        "bf16",
	}
	wantBytes, err := geom.ExpectedBytes()
	if err != nil {
		panic(err)
	}
	payload := make([]byte, wantBytes)
	for i := range payload {
		payload[i] = byte((i*7 + 3) & 0xff)
	}
	in := disagg.KVBundle{
		RequestID:    "frame-1",
		PromptTokens: []int32{1, 2, 3},
		FirstToken:   42,
		Geometry:     geom,
		Data:         payload,
	}

	var buf bytes.Buffer
	if err := disagg.WriteKVFrame(&buf, in, disagg.DefaultMaxKVBytes); err != nil {
		panic(err)
	}
	out, err := disagg.ReadKVFrame(&buf, disagg.DefaultMaxKVBytes)
	if err != nil {
		panic(err)
	}
	fmt.Println(out.RequestID, out.FirstToken, len(out.Data), out.Checksum == disagg.ChecksumKV(out.Data))
	// Output:
	// frame-1 42 768 true
}
