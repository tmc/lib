package servebenchcmd

import (
	"bufio"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// mockStream holds what a mock server streamed for one request.
type mockStream struct {
	status int
	role   bool     // a role-only chunk came first
	chunks []string // text of each text-bearing chunk
	usage  int      // completion_tokens, or -1
	done   bool
}

func (m mockStream) text() string { return strings.Join(m.chunks, "") }

func postMock(t *testing.T, h http.Handler, path, body string) mockStream {
	t.Helper()
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest("POST", path, strings.NewReader(body)))
	out := mockStream{status: rec.Code, usage: -1}
	if rec.Code != http.StatusOK {
		return out
	}
	sc := bufio.NewScanner(rec.Body)
	for sc.Scan() {
		data, ok := strings.CutPrefix(sc.Text(), "data: ")
		if !ok {
			continue
		}
		if data == "[DONE]" {
			out.done = true
			break
		}
		var c chunk
		if err := json.Unmarshal([]byte(data), &c); err != nil {
			t.Fatalf("bad event %q: %v", data, err)
		}
		if c.Usage != nil {
			out.usage = c.Usage.CompletionTokens
		}
		if s := c.text(); s != "" {
			out.chunks = append(out.chunks, s)
		} else if len(c.Choices) > 0 && len(out.chunks) == 0 {
			out.role = true
		}
	}
	return out
}

func newTestMock(t *testing.T, args ...string) *mockServer {
	t.Helper()
	c, err := parseMockFlags(append([]string{"-ttft=0", "-itl=0"}, args...), io.Discard)
	if err != nil {
		t.Fatal(err)
	}
	return newMockServer(c)
}

const (
	promptA = `{"prompt":"one two three","max_tokens":5,"stream":true}`
	promptB = `{"prompt":"one two four","max_tokens":5,"stream":true}`
)

func TestMockOutput(t *testing.T) {
	base := postMock(t, newTestMock(t), "/v1/completions", promptA)
	if len(base.chunks) != 5 || base.usage != 5 || !base.done || base.role {
		t.Fatalf("completions stream = %+v, want 5 chunks, usage 5, [DONE], no role chunk", base)
	}
	tokens := strings.Fields(base.text())

	tests := []struct {
		name      string
		args      []string
		path      string
		body      string
		chunks    int
		same      int // leading tokens equal to base's; -1: all
		wantRole  bool
		wantUsage int
	}{
		{"repeat", nil, "/v1/completions", promptA, 5, -1, false, 5},
		{"other server", nil, "/v1/completions", promptA, 5, -1, false, 5},
		{"other prompt", nil, "/v1/completions", promptB, 5, 0, false, 5},
		{"chat", nil, "/v1/chat/completions", `{"messages":[{"role":"user","content":"one two three"}],"max_tokens":5,"stream":true}`, 5, -1, true, 5},
		{"chunk 2", []string{"-chunk=2"}, "/v1/completions", promptA, 3, -1, false, 5},
		{"chunk 9", []string{"-chunk=9"}, "/v1/completions", promptA, 1, -1, false, 5},
		{"diverge 3", []string{"-diverge-at=3"}, "/v1/completions", promptA, 5, 3, false, 5},
		{"diverge 0", []string{"-diverge-at=0"}, "/v1/completions", promptA, 5, 0, false, 5},
		{"diverge past end", []string{"-diverge-at=5"}, "/v1/completions", promptA, 5, -1, false, 5},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := postMock(t, newTestMock(t, tt.args...), tt.path, tt.body)
			if got.status != http.StatusOK || !got.done {
				t.Fatalf("status %d done %v", got.status, got.done)
			}
			if len(got.chunks) != tt.chunks || got.role != tt.wantRole || got.usage != tt.wantUsage {
				t.Errorf("chunks %d role %v usage %d, want %d %v %d", len(got.chunks), got.role, got.usage, tt.chunks, tt.wantRole, tt.wantUsage)
			}
			gotTokens := strings.Fields(got.text())
			if len(gotTokens) != len(tokens) {
				t.Fatalf("%d tokens, want %d", len(gotTokens), len(tokens))
			}
			same := 0
			for same < len(tokens) && gotTokens[same] == tokens[same] {
				same++
			}
			want := tt.same
			if want < 0 {
				want = len(tokens)
			}
			if same != want {
				t.Errorf("first %d tokens match base, want %d: %q vs %q", same, want, gotTokens, tokens)
			}
			// Once diverged, every later token differs.
			for i := same; i < len(tokens); i++ {
				if gotTokens[i] == tokens[i] {
					t.Errorf("token %d %q matches base after divergence", i, gotTokens[i])
				}
			}
		})
	}
}

func TestMockBadRequest(t *testing.T) {
	tests := []struct{ name, body string }{
		{"not json", `{`},
		{"not streaming", `{"prompt":"a","max_tokens":2}`},
		{"no max_tokens", `{"prompt":"a","stream":true}`},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := postMock(t, newTestMock(t), "/v1/completions", tt.body); got.status != http.StatusBadRequest {
				t.Errorf("status %d, want 400", got.status)
			}
		})
	}
}

func TestMockMetrics(t *testing.T) {
	tests := []struct {
		name       string
		args       []string
		bodies     []string
		wantPrompt int
		wantCached int
	}{
		{"distinct", nil, []string{promptA, promptB}, 6, 0},
		{"repeat", nil, []string{promptA, promptB, promptA}, 9, 3},
		{"repeat no cache", []string{"-cache=false"}, []string{promptA, promptA}, 6, 0},
		{"chunk 2", []string{"-chunk=2"}, []string{promptA}, 3, 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s := newTestMock(t, tt.args...)
			for _, b := range tt.bodies {
				postMock(t, s, "/v1/completions", b)
			}
			rec := httptest.NewRecorder()
			s.ServeHTTP(rec, httptest.NewRequest("GET", "/metrics", nil))
			e, err := parseExposition(rec.Body)
			if err != nil {
				t.Fatal(err)
			}
			got := e.sum
			want := map[string]float64{
				"sglang:prompt_tokens":     float64(tt.wantPrompt),
				"sglang:cached_tokens":     float64(tt.wantCached),
				"sglang:num_requests":      float64(len(tt.bodies)),
				"sglang:generation_tokens": float64(5 * len(tt.bodies)),
			}
			for k, v := range want {
				if got[k] != v {
					t.Errorf("%s = %v, want %v", k, got[k], v)
				}
			}
		})
	}
}

func TestMockFlags(t *testing.T) {
	tests := []struct {
		args    []string
		wantErr string
	}{
		{nil, ""},
		{[]string{"-chunk=0"}, "-chunk must be at least 1"},
		{[]string{"-ttft=-1ms"}, "must not be negative"},
		{[]string{"-itl=-1ms"}, "must not be negative"},
		{[]string{"-diverge-at=-2"}, "-diverge-at must be -1"},
		{[]string{"extra"}, "unexpected arguments"},
	}
	for _, tt := range tests {
		_, err := parseMockFlags(tt.args, io.Discard)
		if tt.wantErr == "" {
			if err != nil {
				t.Errorf("parseMockFlags(%q) = %v", tt.args, err)
			}
			continue
		}
		if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
			t.Errorf("parseMockFlags(%q) = %v, want %q", tt.args, err, tt.wantErr)
		}
	}
}

func TestMockCmd(t *testing.T) {
	pr, pw := io.Pipe()
	go mockCmd([]string{"-addr", "127.0.0.1:0", "-ttft=0", "-itl=0"}, pw, io.Discard)
	line, err := bufio.NewReader(pr).ReadString('\n')
	if err != nil {
		t.Fatal(err)
	}
	url, ok := strings.CutPrefix(strings.TrimSpace(line), "servebench mock: serving ")
	if !ok {
		t.Fatalf("first line %q does not name the address", line)
	}
	resp, err := http.Post(url+"/v1/completions", "application/json", strings.NewReader(promptA))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(resp.Body)
	if resp.StatusCode != http.StatusOK || !strings.HasSuffix(string(body), "data: [DONE]\n\n") {
		t.Fatalf("POST %s: %s\n%s", url, resp.Status, body)
	}
}
