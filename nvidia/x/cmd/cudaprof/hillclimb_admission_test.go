package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/hotswap"
	"github.com/tmc/lib/nvidia/x/compile/hotswap/httpapi"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/host/receipt"
	"github.com/tmc/lib/nvidia/x/host/timing"
	"github.com/tmc/lib/nvidia/x/obs/diag/kernelcheck"
)

func TestHillclimbPromotionAuthorizesHTTPAdmission(t *testing.T) {
	dir := t.TempDir()
	// This loader never opens CUDA. Keep the service's coordination files in
	// a private test namespace and do not use an inherited device lease.
	t.Setenv("GPU_LOCKDIR", filepath.Join(dir, "coordination", "lock"))
	t.Setenv("GPU_LOCK_HELD", "")

	const entry = "addk"
	const name = "vector-add"
	fixture := filepath.Join("..", "..", "isa", "sass", "testdata", "roundtrip", "sm121a-roundtrip")
	candidate, err := kernelcheck.ReadCubin(fixture + ".cubin.hex")
	if err != nil {
		t.Fatal(err)
	}
	listing, err := os.ReadFile(fixture + ".sass")
	if err != nil {
		t.Fatal(err)
	}
	// The extra trailing byte gives the baseline a distinct image identity
	// without changing the checked ELF sections. The timing and profile
	// observations below are planted and make no device performance claim.
	baseline := append(bytes.Clone(candidate), 0)
	writeImage := func(name string, data []byte) string {
		t.Helper()
		path := filepath.Join(dir, name+".cubin")
		if err := os.WriteFile(path, data, 0600); err != nil {
			t.Fatal(err)
		}
		return path
	}
	o := hillclimbOptions{
		cohort: "sm_121a", kernel: entry, ledger: filepath.Join(dir, "cohort.jsonl"),
		base: writeImage("baseline", baseline), candidate: writeImage("candidate", candidate),
	}
	badImage := writeImage("malformed", []byte("not an ELF image"))
	otherImage := writeImage("different-candidate", append(bytes.Clone(candidate), 1))
	launch := kernelcheck.DefaultLaunchParams().LaunchContract()
	evidence := hillclimbFixture(t, launch)
	r, err := receipt.Parse(evidence.Receipt)
	if err != nil {
		t.Fatal(err)
	}
	r.Baseline.SHA256, r.Baseline.Kernel = receipt.DigestBytes(baseline), entry
	r.Candidate.SHA256, r.Candidate.Kernel = receipt.DigestBytes(candidate), entry
	for _, pair := range []struct {
		profile *hillclimbProfile
		digest  string
	}{{&evidence.Base, r.Baseline.SHA256}, {&evidence.Target, r.Candidate.SHA256}} {
		pair.profile.CubinSHA256 = pair.digest
		pair.profile.Stallmap.CubinSHA256 = strings.TrimPrefix(pair.digest, "sha256:")
		pair.profile.Stallmap.Kernel = entry
		for _, verdict := range pair.profile.Verdicts {
			verdict.Kernel = entry
		}
	}
	canonical, err := r.MarshalIndent()
	if err != nil {
		t.Fatal(err)
	}
	evidence.Receipt = canonical
	receiptID := receipt.DigestBytes(canonical)

	// Use the CLI's actual evaluator and ledger. The host test supplies the
	// repository's byte-checked disassembly so it can run without nvdisasm
	// or generated native SASS tables.
	check := func(path, _ string, kernel string, contract receipt.LaunchContract) ([]byte, *kernelcheck.StaticResult, error) {
		image, err := kernelcheck.ReadCubin(path)
		if err != nil {
			return nil, nil, err
		}
		result, err := kernelcheck.CheckStatic(image, string(listing), kernel, contract)
		return image, result, err
	}

	for _, tc := range []struct {
		name, image, reason string
		stage               int
		equalWall           bool
		admits              bool
	}{
		{name: "static refusal", image: badImage, reason: "candidate_static_rejected", stage: 1},
		{name: "equal wall", image: o.candidate, reason: "wall_time_not_improved", stage: 2, equalWall: true},
		{name: "promotion", image: o.candidate, stage: 2, admits: true},
		{name: "wrong artifact does not revoke", image: otherImage, reason: "receipt_identity_mismatch", stage: 2, admits: true},
		{name: "revoked after restart", image: o.candidate, reason: "wall_time_not_improved", stage: 2, equalWall: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			opts := o
			opts.candidate = tc.image
			e := evidence
			if tc.equalWall {
				e.AB = append([]timing.Block(nil), e.AA...)
			}
			decision := evaluateHillclimb(opts, launch, check, func() (hillclimbEvidence, []byte, error) {
				data, err := json.Marshal(e)
				return e, data, err
			})
			if decision.Stage != tc.stage || decision.DeadEnd != tc.reason || decision.Promoted != (tc.reason == "") {
				t.Fatalf("decision = %+v, want stage %d and reason %q", decision, tc.stage, tc.reason)
			}
			wantReceipt := receiptID
			if tc.stage == 1 || tc.reason == "receipt_identity_mismatch" {
				wantReceipt = ""
			}
			if decision.ReceiptSHA256 != wantReceipt {
				t.Fatalf("decision receipt = %q, want %q", decision.ReceiptSHA256, wantReceipt)
			}
			if err := appendHillclimb(opts, decision); err != nil {
				t.Fatal(err)
			}
			// The trusted producer sealed this fixture-owned journal before
			// startup. The serving owner receives the pin separately, then
			// opens the snapshot again and builds a fresh service and handler.
			sealed, err := os.ReadFile(opts.ledger)
			if err != nil {
				t.Fatal(err)
			}
			pin := receipt.DigestBytes(sealed)
			snapshot, err := os.Open(opts.ledger)
			if err != nil {
				t.Fatal(err)
			}
			authorize, err := httpapi.NewPromotionAuthorizer(snapshot, pin, opts.cohort)
			if err = errors.Join(err, snapshot.Close()); err != nil {
				t.Fatal(err)
			}
			if decision.Promoted {
				tampered := append(bytes.Clone(sealed), ' ')
				if bad, err := httpapi.NewPromotionAuthorizer(bytes.NewReader(tampered), pin, opts.cohort); err == nil || bad != nil {
					t.Fatalf("modified snapshot accepted: %v", err)
				}
			}

			loader := &hillclimbAdmissionLoader{images: map[string][]byte{"baseline": baseline, "candidate": candidate}}
			s, err := hotswap.NewService(loader)
			if err != nil {
				t.Fatal(err)
			}
			// The fake loader uses symbolic code, not executable CUBINs.
			hotswap.ConfigureCubinVet(s, hotswap.CubinVetConfig{Skip: true})
			closeService := s.Close
			t.Cleanup(func() {
				ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
				defer cancel()
				if err := closeService(ctx); err != nil {
					t.Error(err)
				}
			})
			ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
			defer cancel()
			if _, err := s.Register(ctx, name, hotswap.Source{Entry: entry, Code: "baseline"}, "fixture"); err != nil {
				t.Fatal(err)
			}
			if _, err := s.SetCheck(name, hotswap.CheckConfig{Checker: func(context.Context, hotswap.State) error { return nil }}, "test owner"); err != nil {
				t.Fatal(err)
			}
			prior, err := s.Status(name)
			if err != nil {
				t.Fatal(err)
			}

			handler, err := httpapi.New(s, httpapi.Resources{AdmissionGate: &httpapi.AdmissionGate{
				Authorize: authorize,
				LaunchContract: func(_ context.Context, active hotswap.State) (receipt.LaunchContract, error) {
					if active.CUBINSHA256 != r.Baseline.SHA256 {
						return receipt.LaunchContract{}, errors.New("unexpected active image")
					}
					return launch, nil
				},
				SASS: func(digest string) string {
					if digest == r.Candidate.SHA256 {
						return string(listing)
					}
					return ""
				},
			}})
			if err != nil {
				t.Fatal(err)
			}

			closeService = handler.Close

			// The same valid receipt accompanies every attempt. Only the
			// decision loaded under the independently trusted pin can approve it.
			req := httpapi.Request{Name: name, Label: tc.name, Source: hotswap.Source{Entry: entry, Code: "candidate"}, Receipt: canonical}
			body, err := json.Marshal(req)
			if err != nil {
				t.Fatal(err)
			}
			w := httptest.NewRecorder()
			handler.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/v1/push", bytes.NewReader(body)).WithContext(ctx))
			var response httpapi.Response
			if err := json.Unmarshal(w.Body.Bytes(), &response); err != nil {
				t.Fatalf("decode status %d: %v", w.Code, err)
			}
			active, err := s.Status(name)
			if err != nil {
				t.Fatal(err)
			}
			if !tc.admits {
				if w.Code != http.StatusUnprocessableEntity || response.Failure == nil ||
					response.Failure.Code != "admission_rejected" || !strings.Contains(response.Failure.Message, "not promoted in the pinned snapshot") ||
					active != prior || loader.compiles != 1 || len(loader.loaded) != 1 {
					t.Fatalf("unpromoted push changed state: status=%d body=%s active=%+v loads=%v", w.Code, w.Body, active, loader.loaded)
				}
				return
			}
			if w.Code != http.StatusOK || response.Failure != nil || response.Push == nil || !response.Push.Published ||
				response.Push.Selected != active || active.Generation <= prior.Generation || active.ReceiptSHA256 != receiptID ||
				active.CUBINSHA256 != r.Candidate.SHA256 || loader.compiles != 2 ||
				len(loader.loaded) != 2 || loader.loaded[1] != r.Candidate.SHA256 {
				t.Fatalf("promoted push = status %d body %s active %+v loads %v", w.Code, w.Body, active, loader.loaded)
			}
		})
	}
	journal, err := os.ReadFile(o.ledger)
	if err != nil {
		t.Fatal(err)
	}
	rows := bytes.Split(bytes.TrimSuffix(journal, []byte("\n")), []byte("\n"))
	if len(rows) != 5 {
		t.Fatalf("ledger has %d decisions", len(rows))
	}
	var promoted struct {
		Promoted      bool   `json:"promoted"`
		ReceiptSHA256 string `json:"receipt_sha256"`
	}
	if err := json.Unmarshal(rows[2], &promoted); err != nil || !promoted.Promoted || promoted.ReceiptSHA256 != receiptID {
		t.Fatalf("promoted ledger entry = %+v, err=%v", promoted, err)
	}
}

type hillclimbAdmissionLoader struct {
	images   map[string][]byte
	compiles int
	loaded   []string
}

func (l *hillclimbAdmissionLoader) Compile(_ context.Context, src hotswap.Source) (*hotswap.Compilation, error) {
	l.compiles++
	image := l.images[src.Code]
	if len(image) == 0 {
		return nil, errors.New("unknown fixture source")
	}
	const ptx = ".version 7.0\n.target sm_70\n.address_size 64\n.visible .entry addk(.param .u64 a, .param .u64 b, .param .u64 c, .param .u32 n) { ret; }"
	return hotswap.NewCompilationWithCUBIN(ptx, src.Code, src.Entry, image), nil
}

func (l *hillclimbAdmissionLoader) Load(_ context.Context, c *hotswap.Compilation) (hotswap.Kernel, error) {
	image, err := c.CUBIN()
	if err != nil {
		return nil, err
	}
	l.loaded = append(l.loaded, receipt.DigestBytes(image))
	return hillclimbAdmissionKernel(len(l.loaded)), nil
}

type hillclimbAdmissionKernel driver.Function

func (k hillclimbAdmissionKernel) Raw() driver.Function { return driver.Function(k) }
func (hillclimbAdmissionKernel) Close() error           { return nil }
func (hillclimbAdmissionKernel) Launch(cuda.Config, ...any) error {
	return errors.New("host fixture cannot launch")
}
func (hillclimbAdmissionKernel) Wait(context.Context, *cuda.Stream) error {
	return errors.New("host fixture cannot wait for a device")
}
