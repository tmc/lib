package servebenchcmd

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestDoStreamTokens(t *testing.T) {
	tests := []struct {
		name       string
		events     []string
		wantTokens int
		wantOutput int // usage output, or -1
	}{
		{"one per chunk", []string{
			`{"choices":[{"text":" a"}]}`,
			`{"choices":[{"text":" b"}]}`,
		}, 2, -1},
		{"final usage only", []string{
			`{"choices":[{"text":" a b"}]}`,
			`{"choices":[{"text":" c"}]}`,
			`{"choices":[],"usage":{"prompt_tokens":1,"completion_tokens":3}}`,
		}, 2, 3},
		{"running usage", []string{
			`{"choices":[{"text":" a b"}],"usage":{"prompt_tokens":1,"completion_tokens":2}}`,
			`{"choices":[{"text":" c"}],"usage":{"prompt_tokens":1,"completion_tokens":3}}`,
			`{"choices":[],"usage":{"prompt_tokens":1,"completion_tokens":3}}`,
		}, 3, 3},
		{"token step ids", []string{
			`{"choices":[{"text":" a b c"}],"token_step_ids":[1,1,2]}`,
			`{"choices":[{"text":" d"}],"step_id":3}`,
		}, 4, -1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				for _, e := range tt.events {
					fmt.Fprintf(w, "data: %s\n\n", e)
				}
				fmt.Fprint(w, "data: [DONE]\n\n")
			}))
			defer srv.Close()
			var r Request
			do(context.Background(), srv.Client(), srv.URL, []byte(`{}`), &r)
			if r.Error != "" {
				t.Fatal(r.Error)
			}
			if r.StreamTokens != tt.wantTokens || r.UsageOutput != tt.wantOutput {
				t.Errorf("stream tokens %d usage %d, want %d %d", r.StreamTokens, r.UsageOutput, tt.wantTokens, tt.wantOutput)
			}
			wantOut := tt.wantOutput
			if wantOut < 0 {
				wantOut = tt.wantTokens
			}
			if r.OutputTokens != wantOut {
				t.Errorf("output tokens %d, want %d", r.OutputTokens, wantOut)
			}
			if len(r.TokenArrivalUnixNs) != tt.wantTokens {
				t.Errorf("%d token arrivals, want %d", len(r.TokenArrivalUnixNs), tt.wantTokens)
			}
			var text strings.Builder
			for _, e := range tt.events {
				if i := strings.Index(e, `"text":"`); i >= 0 {
					rest := e[i+len(`"text":"`):]
					text.WriteString(rest[:strings.IndexByte(rest, '"')])
				}
			}
			sum := sha256.Sum256([]byte(text.String()))
			if want := hex.EncodeToString(sum[:]); r.OutputSHA256 != want {
				t.Errorf("output hash %s, want sha256(%q)", r.OutputSHA256, text.String())
			}
		})
	}
}
