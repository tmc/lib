package serve_test

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"net/http"
	"net/http/httptest"
	"strings"

	nnserve "github.com/tmc/lib/nvidia/x/nn/serve"
)

// echoEngine generates the prompt back, one token at a time.
type echoEngine struct{}

func (echoEngine) Generate(ctx context.Context, req *nnserve.Request, emit func([]int32) error) (nnserve.Finish, error) {
	for i, t := range req.Input {
		if i == int(req.Sampling.MaxNewTokens) {
			break
		}
		if err := emit([]int32{t}); err != nil {
			return nnserve.Finish{}, err
		}
	}
	return nnserve.Finish{Reason: nnserve.FinishLength}, nil
}

func (echoEngine) Flush(context.Context) error { return nil }

func Example() {
	srv, err := nnserve.NewSGLangServer(echoEngine{}, nnserve.SGLangConfig{
		ModelPath:     "models/echo",
		ContextLength: 4096,
	})
	if err != nil {
		log.Fatal(err)
	}
	ts := httptest.NewServer(srv.HTTP())
	defer ts.Close()

	body := `{"input_ids": [11, 12, 13], "sampling_params": {"max_new_tokens": 2}}`
	resp, err := http.Post(ts.URL+"/generate", "application/json", strings.NewReader(body))
	if err != nil {
		log.Fatal(err)
	}
	defer resp.Body.Close()
	var out struct {
		OutputIDs []int32 `json:"output_ids"`
		MetaInfo  struct {
			FinishReason     json.RawMessage `json:"finish_reason"`
			CompletionTokens int             `json:"completion_tokens"`
		} `json:"meta_info"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		log.Fatal(err)
	}
	fmt.Println(out.OutputIDs, out.MetaInfo.CompletionTokens, string(out.MetaInfo.FinishReason))
	// Output:
	// [11 12] 2 {"type":"length","length":2}
}

// ExampleSGLangServer_GRPC serves the gRPC service and the HTTP API on one
// unencrypted port, as an SGLang worker started with a gRPC port does on two.
func ExampleSGLangServer_GRPC() {
	srv, err := nnserve.NewSGLangServer(echoEngine{}, nnserve.SGLangConfig{
		ModelPath:     "models/echo",
		ContextLength: 4096,
	})
	if err != nil {
		log.Fatal(err)
	}
	api, grpc := srv.HTTP(), srv.GRPC()
	h := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasPrefix(r.Header.Get("Content-Type"), "application/grpc") {
			grpc.ServeHTTP(w, r)
			return
		}
		api.ServeHTTP(w, r)
	})
	hs := &http.Server{Addr: "localhost:30001", Handler: h, Protocols: new(http.Protocols)}
	hs.Protocols.SetHTTP1(true)
	hs.Protocols.SetUnencryptedHTTP2(true)
	_ = hs // call hs.ListenAndServe() to serve
}
