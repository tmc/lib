package httpapi

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/compile/hotswap"
	"github.com/tmc/lib/nvidia/x/host/receipt"
	"github.com/tmc/lib/nvidia/x/obs/diag/kernelcheck"
	"github.com/tmc/lib/nvidia/x/tile/layout"
)

type admissionService struct {
	fakeService
	active   hotswap.State
	image    []byte
	ptx      string
	geometry *hotswap.LaunchGeometry
	loads    int
}

func (s *admissionService) PushWithAdmission(ctx context.Context, name string, src hotswap.Source, label string, admit hotswap.CandidateAdmission) (*hotswap.PushResult, error) {
	digest, err := admit(ctx, hotswap.AdmissionCandidate{Baseline: s.active, Geometry: s.geometry, Entry: src.Entry, PTX: s.ptx, CUBIN: s.image})
	if err != nil {
		return nil, admissionRefusal(err)
	}
	s.loads++
	s.active.Generation++
	s.active.CUBINSHA256 = receipt.DigestBytes(s.image)
	s.active.ReceiptSHA256 = digest
	return &hotswap.PushResult{State: s.active, Selected: s.active, Published: true}, nil
}

func gateReceipt(base, candidate []byte, timing receipt.Timing) *receipt.Receipt {
	launch := kernelcheck.DefaultLaunchParams().LaunchContract()
	correctness := receipt.Correctness{
		Workload: "vector_add", Reference: "f32-sum",
		Input:     receipt.InputSpec{Generator: "fixed-seed", Seed: 1, N: timing.N, DType: "f32"},
		Tolerance: receipt.Tolerance{Mode: receipt.ToleranceBitExact}, Verdict: receipt.Pass,
	}
	tool := receipt.DigestBytes([]byte("test tool"))
	return &receipt.Receipt{
		Format: receipt.FormatVersion, CreatedAt: "2026-11-18T22:00:00Z", Verdict: receipt.Pass, Scope: receipt.ScopeIsolatedKernel,
		Baseline:    receipt.KernelArtifact{Kernel: "addk", SHA256: receipt.DigestBytes(base), Launch: launch},
		Candidate:   receipt.KernelArtifact{Kernel: "addk", SHA256: receipt.DigestBytes(candidate), Launch: launch},
		Correctness: &correctness, Timing: &timing,
		Checks: []receipt.Check{
			{Name: receipt.CheckStaticContract, DefinitionDigest: receipt.StaticContractGateDigest(), Tool: "test", ToolSHA256: tool, Verdict: receipt.Pass},
			{Name: receipt.CheckDeviceParity, DefinitionDigest: receipt.DeviceParityGateDigest(correctness), Tool: "test", ToolSHA256: tool, Verdict: receipt.Pass},
			{Name: receipt.CheckPairedTiming, DefinitionDigest: receipt.PairedTimingGateDigest(timing), Tool: "test", ToolSHA256: tool, Verdict: receipt.Pass},
		},
	}
}

func TestReceiptAdmission(t *testing.T) {
	const fixture = "../../../isa/sass/testdata/roundtrip/sm121a-roundtrip"
	image, err := kernelcheck.ReadCubin(fixture + ".cubin.hex")
	if err != nil {
		t.Fatal(err)
	}
	listing, err := os.ReadFile(fixture + ".sass")
	if err != nil {
		t.Fatal(err)
	}
	base := []byte("original image")
	timing := receipt.Timing{
		N: 512, Warmup: 2, Rounds: 16, OrderRandomization: receipt.OrderInterleavedPCG64, BootstrapResamples: 100,
		BaselineMedianUs: 100, CandidateMedianUs: 70, MedianSpeedup: 1.42, CI95: [2]float64{1.39, 1.45},
		Threshold: 1.02, DeviceName: "fixture device", DriverVersion: "fixture driver", Verdict: receipt.Pass,
		PersistenceReset: true, PostParity: &receipt.PostParity{Checked: 16, Passed: 16},
	}
	for _, tt := range []struct {
		name          string
		mutate        func(*receipt.Receipt, *admissionService)
		omit          bool
		authorization bool
		want          string
	}{
		{name: "passes"},
		{name: "missing", omit: true, want: "kernelreceipt/v0 is required"},
		{name: "untrusted", authorization: true, want: "not authorized"},
		{name: "noncanonical check", mutate: func(r *receipt.Receipt, _ *admissionService) {
			r.Checks[0].DefinitionDigest = receipt.DigestBytes([]byte("different static policy"))
		}, want: "passing canonical static-contract"},
		{name: "baseline changed", mutate: func(_ *receipt.Receipt, s *admissionService) {
			s.active.CUBINSHA256 = receipt.DigestBytes([]byte("other"))
		}, want: "selected baseline"},
		{name: "candidate differs", mutate: func(_ *receipt.Receipt, s *admissionService) { s.image = []byte("other") }, want: "compiled candidate CUBIN"},
		{name: "invalid image with matching digest", mutate: func(r *receipt.Receipt, s *admissionService) {
			s.image = []byte("not a cubin")
			r.Candidate.SHA256 = receipt.DigestBytes(s.image)
		}, want: "kernelcheck"},
		{name: "identical", mutate: func(r *receipt.Receipt, _ *admissionService) { r.Candidate.SHA256 = r.Baseline.SHA256 }, want: "identical"},
		{name: "regression disguised by threshold", mutate: func(r *receipt.Receipt, _ *admissionService) {
			r.Timing.CandidateMedianUs, r.Timing.MedianSpeedup, r.Timing.Threshold = 110, .91, .85
			r.Timing.CI95 = [2]float64{.89, .94}
			r.Checks[2].DefinitionDigest = receipt.PairedTimingGateDigest(*r.Timing)
		}, want: "paired timing improvement"},
		{name: "failed parity", mutate: func(r *receipt.Receipt, _ *admissionService) {
			r.Correctness.MaxAbsDiff, r.Correctness.Mismatches = 1, 1
			r.Correctness.Verdict, r.Verdict, r.Checks[1].Verdict = receipt.Fail, receipt.Fail, receipt.Fail
		}, want: "must pass parity"},
		{name: "active geometry changed", mutate: func(_ *receipt.Receipt, s *admissionService) { s.geometry = &hotswap.LaunchGeometry{} }, want: "differs from active geometry"},
		{name: "changed launch", mutate: func(r *receipt.Receipt, _ *admissionService) {
			r.Candidate.Launch.Block = [3]uint32{256, 1, 1}
		}, want: "changes the serving launch"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			s := &admissionService{image: image, active: hotswap.State{Entry: "addk", CUBINSHA256: receipt.DigestBytes(base), Generation: 1}}
			r := gateReceipt(base, image, timing)
			if tt.mutate != nil {
				tt.mutate(r, s)
			}
			prior := s.active
			data, err := r.MarshalIndent()
			if err != nil {
				t.Fatal(err)
			}
			digest := receipt.DigestBytes(data)
			gate := &AdmissionGate{Authorize: func(_ context.Context, d string) error {
				if d != digest || tt.authorization {
					return errors.New("unknown trusted receipt")
				}
				return nil
			}, LaunchContract: func(context.Context, hotswap.State) (receipt.LaunchContract, error) {
				return kernelcheck.DefaultLaunchParams().LaunchContract(), nil
			}, SASS: func(string) string { return string(listing) }}
			handler, err := New(s, Resources{AdmissionGate: gate})
			if err != nil {
				t.Fatal(err)
			}
			q := Request{Name: "vecadd", Label: "candidate", Source: hotswap.Source{Entry: "addk"}}
			if !tt.omit {
				q.Receipt = data
			}
			body, err := json.Marshal(q)
			if err != nil {
				t.Fatal(err)
			}
			w := httptest.NewRecorder()
			handler.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/v1/push", bytes.NewReader(body)))
			if tt.want != "" {
				if w.Code != http.StatusUnprocessableEntity || !strings.Contains(w.Body.String(), "admission_rejected") || !strings.Contains(w.Body.String(), tt.want) || s.active != prior || s.loads != 0 {
					t.Fatalf("status=%d, body=%s, active=%+v, loads=%d", w.Code, w.Body, s.active, s.loads)
				}
				return
			}
			if w.Code != http.StatusOK || s.active.Generation != 2 || s.loads != 1 || s.active.ReceiptSHA256 != digest {
				t.Fatalf("status=%d, body=%s, active=%+v, loads=%d", w.Code, w.Body, s.active, s.loads)
			}
		})
	}
}

func TestGuardedEndpointsRefuseActivationWithoutReceipt(t *testing.T) {
	s := new(admissionService)
	handler, err := New(s, Resources{AdmissionGate: &AdmissionGate{Authorize: func(context.Context, string) error { return nil }, LaunchContract: func(context.Context, hotswap.State) (receipt.LaunchContract, error) {
		return kernelcheck.DefaultLaunchParams().LaunchContract(), nil
	}}})
	if err != nil {
		t.Fatal(err)
	}
	for _, endpoint := range []string{"register", "register_graph", "select", "watch", "register_stage", "push_stage", "revert_stage", "set_compile_flags", "set_geometry", "set_check", "set_watch_paths"} {
		t.Run(endpoint, func(t *testing.T) {
			s.calls = nil
			w := httptest.NewRecorder()
			handler.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/v1/"+endpoint, strings.NewReader(`{"name":"vecadd","label":"test"}`)))
			if w.Code != http.StatusUnprocessableEntity || !strings.Contains(w.Body.String(), "admission_rejected") || len(s.calls) != 1 || s.calls[0] != "Err" {
				t.Fatalf("status=%d body=%s calls=%v", w.Code, w.Body, s.calls)
			}
		})
	}
}

const wellSynchronizedAddkPTX = `
.version 8.8
.target sm_90a
.address_size 64

.visible .entry addk()
.reqntid 96, 1, 1
{
	.reg .pred %p<8>;
	.reg .b32 %r<8>;
	.reg .b64 %rd<4>;
	.shared .align 8 .b64 bar;

	mov.u32 %r1, %tid.x;
	setp.ne.u32 %p1, %r1, 0;
	@%p1 bra $L_init_done;
	mbarrier.init.shared::cta.b64 [bar], 1;
$L_init_done:
	bar.sync 0;
	setp.lt.u32 %p1, %r1, 32;
	@%p1 bra $L_done;
	setp.eq.u32 %p2, %r1, 32;
	setp.eq.u32 %p3, %r1, 64;
	@!%p2 bra $L_sync;
	mbarrier.arrive.shared::cta.b64 %rd1, [bar];
$L_wait:
	mbarrier.try_wait.shared::cta.b64 %p4, [bar], %rd1;
	@!%p4 bra $L_wait;
$L_sync:
	bar.sync 1, 64;
	@!%p3 bra $L_done;
	mbarrier.arrive.shared::cta.b64 _, [bar];
$L_done:
	ret;
}
`

const unsynchronizedAddkPTX = `
.version 8.8
.target sm_90a
.address_size 64

.visible .entry addk()
.reqntid 96, 1, 1
{
	.reg .pred %p<8>;
	.reg .b32 %r<8>;
	.shared .align 8 .b64 bar;

	mov.u32 %r1, %tid.x;
	setp.ne.u32 %p1, %r1, 0;
	@%p1 bra $L_init_done;
	mbarrier.init.shared::cta.b64 [bar], 1;
$L_init_done:
	setp.ne.u32 %p2, %r1, 32;
	@%p2 bra $L_done;
	mbarrier.arrive.shared::cta.b64 _, [bar];
$L_done:
	ret;
}
`

func TestReceiptAdmissionCheckSync(t *testing.T) {
	const fixture = "../../../isa/sass/testdata/roundtrip/sm121a-roundtrip"
	image, err := kernelcheck.ReadCubin(fixture + ".cubin.hex")
	if err != nil {
		t.Fatal(err)
	}
	listing, err := os.ReadFile(fixture + ".sass")
	if err != nil {
		t.Fatal(err)
	}
	base := []byte("original image")
	timing := receipt.Timing{
		N: 512, Warmup: 2, Rounds: 16, OrderRandomization: receipt.OrderInterleavedPCG64, BootstrapResamples: 100,
		BaselineMedianUs: 100, CandidateMedianUs: 70, MedianSpeedup: 1.42, CI95: [2]float64{1.39, 1.45},
		Threshold: 1.02, DeviceName: "fixture device", DriverVersion: "fixture driver", Verdict: receipt.Pass,
		PersistenceReset: true, PostParity: &receipt.PostParity{Checked: 16, Passed: 16},
	}
	for _, tt := range []struct {
		name       string
		servicePTX string
		reqPTX     string
		want       string
	}{
		{name: "well synchronized request PTX", reqPTX: wellSynchronizedAddkPTX},
		{name: "well synchronized compiled PTX", servicePTX: wellSynchronizedAddkPTX},
		{name: "planted checksync bug in request PTX", reqPTX: unsynchronizedAddkPTX, want: "checksync refused candidate"},
		{name: "planted checksync bug in compiled PTX", servicePTX: unsynchronizedAddkPTX, want: "checksync refused candidate"},
		{name: "mismatched request and compiled PTX", servicePTX: wellSynchronizedAddkPTX, reqPTX: unsynchronizedAddkPTX, want: "supplied PTX differs"},
		{name: "unparseable PTX", reqPTX: "not valid ptx {{{", want: "not found in candidate PTX"},
		{name: "missing kernel entry in PTX", reqPTX: ".version 8.8\n.target sm_90a\n.address_size 64\n.visible .entry other() { ret; }", want: `kernel "addk" not found`},
	} {
		t.Run(tt.name, func(t *testing.T) {
			s := &admissionService{
				image:  image,
				ptx:    tt.servicePTX,
				active: hotswap.State{Entry: "addk", CUBINSHA256: receipt.DigestBytes(base), Generation: 1},
			}
			r := gateReceipt(base, image, timing)
			data, err := r.MarshalIndent()
			if err != nil {
				t.Fatal(err)
			}
			digest := receipt.DigestBytes(data)
			gate := &AdmissionGate{
				Authorize: func(_ context.Context, d string) error {
					if d != digest {
						return errors.New("unknown trusted receipt")
					}
					return nil
				},
				LaunchContract: func(context.Context, hotswap.State) (receipt.LaunchContract, error) {
					return kernelcheck.DefaultLaunchParams().LaunchContract(), nil
				},
				SyncLaunch: func(context.Context, hotswap.State, receipt.LaunchContract) (layout.SyncLaunch, error) {
					return layout.SyncLaunch{Block: [3]int{96, 1, 1}}, nil
				},
				SASS: func(string) string { return string(listing) },
			}
			handler, err := New(s, Resources{AdmissionGate: gate})
			if err != nil {
				t.Fatal(err)
			}
			q := Request{Name: "vecadd", Label: "candidate", Source: hotswap.Source{Entry: "addk"}, PTX: tt.reqPTX, Receipt: data}
			body, err := json.Marshal(q)
			if err != nil {
				t.Fatal(err)
			}
			w := httptest.NewRecorder()
			handler.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/v1/push", bytes.NewReader(body)))
			if tt.want != "" {
				var resp Response
				if err := json.Unmarshal(w.Body.Bytes(), &resp); err != nil {
					t.Fatalf("decode response %d %s: %v", w.Code, w.Body, err)
				}
				if w.Code != http.StatusUnprocessableEntity || resp.Failure == nil || resp.Failure.Code != "admission_rejected" || !strings.Contains(resp.Failure.Message, tt.want) || s.loads != 0 {
					t.Fatalf("status=%d, body=%s, loads=%d, want 422 containing %q", w.Code, w.Body, s.loads, tt.want)
				}
				return
			}
			if w.Code != http.StatusOK || s.loads != 1 || s.active.ReceiptSHA256 != digest {
				t.Fatalf("status=%d, body=%s, active=%+v, loads=%d", w.Code, w.Body, s.active, s.loads)
			}
		})
	}
}
