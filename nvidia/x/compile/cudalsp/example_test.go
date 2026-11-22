package cudalsp_test

import (
	"context"
	"fmt"
	"net"

	"github.com/tmc/lib/nvidia/x/compile/cudalsp"
)

func ExampleNewEngine() {
	eng := cudalsp.NewEngine(cudalsp.EngineOptions{})
	uri := "file:///example/add.ptx"
	ptxSrc := `.version 8.5
.target sm_90
.address_size 64

.visible .entry add(.param .u64 p0) {
	.reg .b64 %rd1;
	.reg .f32 %f<4>;
	ld.param.u64 %rd1, [p0];
	ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd1];
	ret;
}
`
	snap := eng.OpenDocument(uri, "ptx", 1, ptxSrc)
	syms := snap.DocumentSymbols(uri)
	hints := snap.InlayHints(uri, cudalsp.Range{End: cudalsp.Position{Line: 15}})
	fmt.Println("symbol:", syms[0].Name)
	fmt.Println("hint:", hints[0].Label)
	// Output:
	// symbol: add
	// hint: align: param[0]:16B
}

func ExampleSnapshot_Correlate() {
	eng := cudalsp.NewEngine(cudalsp.EngineOptions{})
	cuURI := "file:///example/add.cu"
	ptxURI := "cudalsp://compile/0011223344556677/add.ptx"

	cuSrc := "__global__ void add(float* p) {\n\tp[0] += 1.0f;\n}\n"
	ptxSrc := `.version 8.5
.target sm_90
.address_size 64
.file 1 "add.cu"
.visible .entry add(.param .u64 p0) {
	.loc 1 2 0
	ret;
}
`
	eng.OpenDocument(cuURI, "cuda", 1, cuSrc)
	_, _, _ = eng.PutVirtualDocument(ptxURI, cudalsp.LangPTX, ptxSrc, "nvrtc:sm_90")

	snap := eng.Snapshot()
	// Without an explicit provenance link, bare symbol names are not joined.
	before := snap.Correlate(cuURI, cudalsp.Position{Line: 1})
	fmt.Println("before link ptx matches:", len(before.PTX))

	snap, _ = eng.LinkArtifacts(cudalsp.ProvenanceLink{
		FromURI:    cuURI,
		FromDigest: snap.Document(cuURI).SHA256,
		ToURI:      ptxURI,
		ToDigest:   snap.Document(ptxURI).SHA256,
		Kind:       "cuda-to-ptx",
		Entry:      "add",
		Provenance: "nvrtc:sm_90",
	})
	after := snap.Correlate(cuURI, cudalsp.Position{Line: 1})
	fmt.Println("after link ptx matches:", len(after.PTX), after.PTX[0].Provenance)
	// Output:
	// before link ptx matches: 0
	// after link ptx matches: 1 nvrtc:sm_90
}

func ExampleClient() {
	local, peer := net.Pipe()
	defer peer.Close()
	ctx := context.Background()
	server := cudalsp.NewServer(nil, cudalsp.ServerConfig{Name: "example"})
	go server.ServeStream(ctx, peer, peer)

	client := cudalsp.NewClient(local)
	defer client.Close()
	info, err := client.Initialize(ctx, cudalsp.InitializeParams{})
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(info.ServerInfo.Name)
	fmt.Println(client.Shutdown(ctx))
	// Output:
	// example
	// <nil>
}
