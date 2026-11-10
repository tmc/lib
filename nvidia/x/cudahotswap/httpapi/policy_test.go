package httpapi

import (
	"context"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudahotswap"
)

type policyService struct {
	fakeService
	check   cudahotswap.CheckConfig
	fixture cudahotswap.FixtureConfig
}

func (s *policyService) SetCheck(_ string, c cudahotswap.CheckConfig, _ string) (cudahotswap.State, error) {
	s.check = c
	return s.mark("SetCheck"), nil
}
func (s *policyService) RecordFixture(_ context.Context, _ string, c cudahotswap.FixtureConfig) (*cudahotswap.Fixture, error) {
	s.fixture = c
	s.mark("RecordFixture")
	return nil, nil
}

const loosePolicy = `{"Rounds":1,"MaxAbs":1,"RMS":1,"MaxULP":1000000,"Exact":false,"NoiseMaxAbs":1,"NoiseRMS":1}`

func policyRequests(t *testing.T, h *Handler) {
	t.Helper()
	for _, q := range []struct{ path, body string }{
		{"/v1/set_check", `{"name":"kernel","label":"agent","checker":"app","keep_on_failure":true,"policy":` + loosePolicy + `}`},
		{"/v1/record_fixture", `{"name":"kernel","label":"agent","stream":"main","geometry":{"Grid":{"X":1,"Y":1,"Z":1},"Block":{"X":1,"Y":1,"Z":1}},"policy":` + loosePolicy + `}`},
	} {
		w := httptest.NewRecorder()
		h.ServeHTTP(w, httptest.NewRequest("POST", q.path, strings.NewReader(q.body)))
		if w.Code != 200 || strings.Contains(w.Body.String(), "failure") {
			t.Fatalf("%s: %d %s", q.path, w.Code, w.Body)
		}
	}
}

func policyResources() Resources {
	return Resources{
		Arguments: map[string][]string{"kernel": {}},
		Checkers:  map[string]cudahotswap.Checker{"app": func(context.Context, cudahotswap.State) error { return nil }},
		Streams:   map[string]*cuda.Stream{"main": {}},
	}
}

// A client must not choose the tolerances of the gate that judges its own push.
func TestClientReplayPolicyDefaultLimits(t *testing.T) {
	s := new(policyService)
	h, err := New(s, policyResources())
	if err != nil {
		t.Fatal(err)
	}
	policyRequests(t, h)
	want := cudahotswap.ReplayPolicy{Rounds: 5, Exact: true}
	if s.check.Policy == nil || *s.check.Policy != want || s.check.KeepOnFailure {
		t.Errorf("set_check policy=%+v keep_on_failure=%v, want %+v and false", s.check.Policy, s.check.KeepOnFailure, want)
	}
	if s.fixture.Policy != want {
		t.Errorf("record_fixture policy=%+v, want %+v", s.fixture.Policy, want)
	}
}

func TestClientReplayPolicyConfiguredLimits(t *testing.T) {
	s := new(policyService)
	r := policyResources()
	r.ReplayLimits = &cudahotswap.ReplayPolicy{Rounds: 2, MaxAbs: 1e-3, RMS: 1e-4, MaxULP: 16, NoiseMaxAbs: 1e-5, NoiseRMS: 1e-6}
	r.AllowKeepOnFailure = true
	h, err := New(s, r)
	if err != nil {
		t.Fatal(err)
	}
	policyRequests(t, h)
	want := *r.ReplayLimits
	if s.check.Policy == nil || *s.check.Policy != want || !s.check.KeepOnFailure {
		t.Errorf("set_check policy=%+v keep_on_failure=%v, want %+v and true", s.check.Policy, s.check.KeepOnFailure, want)
	}
	if s.fixture.Policy != want {
		t.Errorf("record_fixture policy=%+v, want %+v", s.fixture.Policy, want)
	}
	// Tighter requests are kept.
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("POST", "/v1/set_check", strings.NewReader(`{"name":"kernel","label":"agent","checker":"app","policy":{"Rounds":9,"MaxAbs":1e-9,"Exact":true}}`)))
	want = cudahotswap.ReplayPolicy{Rounds: 9, MaxAbs: 1e-9, Exact: true}
	if w.Code != 200 || s.check.Policy == nil || *s.check.Policy != want || s.check.KeepOnFailure {
		t.Errorf("tight set_check policy=%+v keep_on_failure=%v, want %+v and false", s.check.Policy, s.check.KeepOnFailure, want)
	}
}
