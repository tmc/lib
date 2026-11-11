package otlptest

import (
	"context"
	"errors"
	"io"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/internal/testdeadline"
)

func post(t *testing.T, s *Sink, ctx context.Context, path, body string) (*http.Response, string, error) {
	t.Helper()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, s.URL+path, strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := s.Client().Do(req)
	if err != nil {
		return nil, "", err
	}
	defer resp.Body.Close()
	b, err := io.ReadAll(resp.Body)
	return resp, string(b), err
}

func TestSinkResponses(t *testing.T) {
	tests := []struct {
		name       string
		resp       Response
		wantStatus int
		wantBody   string
	}{
		{"ok", OK(), 200, "{}"},
		{"zero value", Response{}, 200, ""},
		{"fail", Fail(503), 503, ""},
		{"status and body", Response{Status: 400, Body: "bad"}, 400, "bad"},
		{"partial metrics", PartialMetrics(2), 200, `{"partialSuccess":{"rejectedDataPoints":"2","errorMessage":"otlptest partial success"}}`},
		{"partial logs", PartialLogs(3), 200, `{"partialSuccess":{"rejectedLogRecords":"3","errorMessage":"otlptest partial success"}}`},
		{"partial spans", PartialSpans(4), 200, `{"partialSuccess":{"rejectedSpans":"4","errorMessage":"otlptest partial success"}}`},
		{"malformed", Malformed(), 200, `{"partialSuccess":`},
		{"slow body", Response{Body: "abc", ByteDelay: time.Millisecond}, 200, "abc"},
		{"delay", Response{Status: 429, Delay: time.Millisecond}, 429, ""},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s := NewSink(tt.resp)
			defer s.Close()
			resp, body, err := post(t, s, t.Context(), "/v1/metrics", `{"resourceMetrics":[]}`)
			if err != nil {
				t.Fatal(err)
			}
			if resp.StatusCode != tt.wantStatus || body != tt.wantBody {
				t.Errorf("got %d %q, want %d %q", resp.StatusCode, body, tt.wantStatus, tt.wantBody)
			}
			if got, want := resp.Header.Get("Content-Type"), tt.resp.Header.Get("Content-Type"); want != "" && got != want {
				t.Errorf("Content-Type = %q, want %q", got, want)
			}
			reqs := s.Requests()
			if len(reqs) != 1 || reqs[0].Status != tt.wantStatus {
				t.Errorf("recorded %+v, want one request answered %d", reqs, tt.wantStatus)
			}
		})
	}
}

func TestSinkScriptThenDefault(t *testing.T) {
	s := NewSink(Fail(503), Fail(502))
	defer s.Close()
	s.Script(Fail(429))
	var got []int
	for range 5 {
		resp, _, err := post(t, s, t.Context(), "/v1/metrics", "{}")
		if err != nil {
			t.Fatal(err)
		}
		got = append(got, resp.StatusCode)
		if len(got) == 4 {
			s.SetDefault(Fail(500))
		}
	}
	want := []int{503, 502, 429, 200, 500}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("statuses = %v, want %v", got, want)
		}
	}
}

func TestSinkRecordsRequests(t *testing.T) {
	s := NewSink()
	defer s.Close()
	if _, _, err := post(t, s, t.Context(), "/v1/logs", `{"resourceLogs":[{"n":12345678901234567890}]}`); err != nil {
		t.Fatal(err)
	}
	if _, _, err := post(t, s, t.Context(), "/v1/traces", `not json`); err != nil {
		t.Fatal(err)
	}
	reqs := s.Requests()
	if len(reqs) != 2 || reqs[0].Seq != 0 || reqs[1].Seq != 1 || reqs[0].Path != "/v1/logs" || reqs[1].Path != "/v1/traces" || reqs[0].Method != http.MethodPost || reqs[0].Header.Get("Content-Type") != "application/json" || reqs[0].TLS {
		t.Fatalf("requests = %+v", reqs)
	}
	v, err := reqs[0].JSON()
	if err != nil {
		t.Fatal(err)
	}
	logs := v["resourceLogs"].([]any)
	if n := logs[0].(map[string]any)["n"]; n.(interface{ String() string }).String() != "12345678901234567890" {
		t.Errorf("number decoded as %v, want exact json.Number", n)
	}
	if _, err := reqs[1].JSON(); err == nil {
		t.Error("JSON accepted a non-JSON body")
	}
}

func TestSinkHold(t *testing.T) {
	t.Run("until cancelled", func(t *testing.T) {
		s := NewSink(Hold())
		defer s.Close()
		ctx, cancel := context.WithCancel(t.Context())
		errc := make(chan error, 1)
		go func() {
			_, _, err := post(t, s, ctx, "/v1/metrics", "{}")
			errc <- err
		}()
		if _, err := s.Await(t.Context(), 1); err != nil {
			t.Fatal(err)
		}
		select {
		case err := <-errc:
			t.Fatalf("held request answered: %v", err)
		case <-time.After(50 * time.Millisecond):
		}
		cancel()
		if err := <-errc; !errors.Is(err, context.Canceled) {
			t.Fatalf("held request ended with %v, want context.Canceled", err)
		}
		if st := s.Requests()[0].Status; st != 0 {
			t.Errorf("cancelled request recorded status %d, want 0", st)
		}
	})
	t.Run("until released", func(t *testing.T) {
		release := make(chan struct{})
		s := NewSink(HoldUntil(release))
		defer s.Close()
		errc := make(chan error, 1)
		go func() {
			_, _, err := post(t, s, t.Context(), "/v1/metrics", "{}")
			errc <- err
		}()
		if _, err := s.Await(t.Context(), 1); err != nil {
			t.Fatal(err)
		}
		close(release)
		wait := testdeadline.Context(t)
		select {
		case err := <-errc:
			if err != nil {
				t.Fatal(err)
			}
		case <-wait.Done():
			t.Fatalf("released request was not answered: %v", context.Cause(wait))
		}
		if st := s.Requests()[0].Status; st != 200 {
			t.Errorf("released request status %d, want 200", st)
		}
	})
	t.Run("released by Close", func(t *testing.T) {
		s := NewSink(Hold())
		errc := make(chan error, 1)
		go func() {
			_, _, err := post(t, s, context.Background(), "/v1/metrics", "{}")
			errc <- err
		}()
		if _, err := s.Await(t.Context(), 1); err != nil {
			t.Fatal(err)
		}
		done := make(chan struct{})
		go func() { s.Close(); close(done) }()
		wait := testdeadline.Context(t)
		select {
		case <-done:
		case <-wait.Done():
			t.Fatalf("Close waited for a held request: %v", context.Cause(wait))
		}
		<-errc
	})
}

func TestSinkAwait(t *testing.T) {
	s := NewSink()
	defer s.Close()
	ctx, cancel := context.WithTimeout(t.Context(), 20*time.Millisecond)
	defer cancel()
	if _, err := s.Await(ctx, 1); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("Await with no request = %v, want deadline exceeded", err)
	}
	go func() {
		for _, body := range []string{`{"a":1}`, `{"b":2}`} {
			post(t, s, context.Background(), "/v1/metrics", body)
		}
	}()
	r, err := s.AwaitMatch(t.Context(), func(r Request) bool { return strings.Contains(string(r.Body), `"b"`) })
	if err != nil {
		t.Fatal(err)
	}
	if r.Seq != 1 {
		t.Errorf("AwaitMatch returned request %d, want 1", r.Seq)
	}
}

func TestTLSSink(t *testing.T) {
	s := NewTLSSink(Fail(503))
	defer s.Close()
	if !strings.HasPrefix(s.URL, "https://") {
		t.Fatalf("URL = %q, want https", s.URL)
	}
	if _, err := http.Post(s.URL+"/v1/metrics", "application/json", strings.NewReader("{}")); err == nil {
		t.Error("default client trusted the sink's certificate")
	}
	for _, want := range []int{503, 200} {
		resp, _, err := post(t, s, t.Context(), "/v1/metrics", "{}")
		if err != nil {
			t.Fatal(err)
		}
		if resp.StatusCode != want {
			t.Errorf("status %d, want %d", resp.StatusCode, want)
		}
	}
	reqs := s.Requests()
	if len(reqs) != 2 || !reqs[0].TLS || !reqs[1].TLS {
		t.Fatalf("requests = %+v, want two over TLS", reqs)
	}
}
