package weightxfer_test

import (
	"bytes"
	"context"
	"errors"
	"io"
	"slices"
	"strings"
	"testing"
	"testing/iotest"

	"github.com/tmc/lib/nvidia/x/cuda/vmmarena"
	"github.com/tmc/lib/nvidia/x/cuda/weightipc"
	"github.com/tmc/lib/nvidia/x/fabric/weightxfer"
)

type partialEngine struct {
	*fakeEngine
	registerErr error
	postErr     error
}

func (e partialEngine) Register(regions []vmmarena.Range, memType weightipc.MemType, device int) (weightxfer.Registration, error) {
	reg, err := e.fakeEngine.Register(regions, memType, device)
	return reg, errors.Join(err, e.registerErr)
}

func (e partialEngine) PostRead(ctx context.Context, peer string, ranges []weightipc.TransferRange) (weightxfer.ReadHandle, error) {
	h, err := e.fakeEngine.PostRead(ctx, peer, ranges)
	return h, errors.Join(err, e.postErr)
}

func TestPartialRegistration(t *testing.T) {
	registerErr := errors.New("register")
	unregErr := errors.New("unregister")
	eng := partialEngine{
		fakeEngine:  &fakeEngine{unregisterErrs: map[int]error{1: unregErr}},
		registerErr: registerErr,
	}
	r, err := weightxfer.NewRunner(eng, 0)
	if err != nil {
		t.Fatal(err)
	}
	plan := makeTwoGroupPlan()
	delete(plan.Groups, [2]weightipc.MemType{weightipc.MemTypeDRAM, weightipc.MemTypeDRAM})
	_, err = r.Transfer(t.Context(), "donor", plan, weightxfer.TransferOptions{
		Blocks: []vmmarena.SegmentBlock{
			{SegmentBase: 0x20000, Base: 0x20000, Size: 4096},
			{SegmentBase: 0x20000, Base: 0x21000, Size: 4096},
		},
	})
	if !errors.Is(err, registerErr) || !errors.Is(err, unregErr) || !errors.Is(r.LastError(), unregErr) {
		t.Fatalf("Transfer = %v, LastError = %v, want register and unregister errors", err, r.LastError())
	}
	if !slices.Equal(eng.events, []string{"register:1", "unregister:1"}) {
		t.Fatalf("events = %v, want cleanup without retry", eng.events)
	}
}

func TestPostPartialHandle(t *testing.T) {
	postErr := errors.New("post")
	releaseErr := errors.New("release")
	eng := partialEngine{
		fakeEngine: &fakeEngine{releaseErrs: map[int]error{1: releaseErr}},
		postErr:    postErr,
	}
	r, err := weightxfer.NewRunner(eng, 0)
	if err != nil {
		t.Fatal(err)
	}
	p, err := r.Post(t.Context(), "donor", []weightipc.TransferRange{{NBytes: 1}})
	if p != nil || !errors.Is(err, postErr) || !errors.Is(err, releaseErr) || !errors.Is(r.LastError(), releaseErr) {
		t.Fatalf("Post = %v, %v, LastError = %v, want nil handle and both errors", p, err, r.LastError())
	}
	if eng.releaseCalls != 1 || eng.activeHandles != 0 {
		t.Fatalf("events = %v, want exactly one release", eng.events)
	}
}

func TestAwaitReleaseError(t *testing.T) {
	releaseErr := errors.New("release")
	eng := &fakeEngine{releaseErrs: map[int]error{1: releaseErr}}
	r, err := weightxfer.NewRunner(eng, 0)
	if err != nil {
		t.Fatal(err)
	}
	p, err := r.Post(t.Context(), "donor", []weightipc.TransferRange{{NBytes: 1}})
	if err != nil {
		t.Fatal(err)
	}
	_, _, _, err = r.Await(t.Context(), []*weightxfer.PostedRead{p})
	if !errors.Is(err, releaseErr) || !errors.Is(r.LastError(), releaseErr) || r.Healthy() {
		t.Fatalf("Await = %v, LastError = %v, want release error", err, r.LastError())
	}
	if err := p.Release(); err != nil {
		t.Fatal(err)
	}
	if eng.releaseCalls != 1 || eng.syncCalls != 1 || eng.activeHandles != 0 {
		t.Fatalf("events = %v, want one release and one sync", eng.events)
	}
}

func TestTransferCleanupErrors(t *testing.T) {
	registerErr := errors.New("register")
	postErr := errors.New("post")
	pollErr := errors.New("poll")
	syncErr := errors.New("sync")
	release1 := errors.New("release 1")
	release2 := errors.New("release 2")
	unreg1 := errors.New("unregister 1")
	unreg2 := errors.New("unregister 2")

	for _, tt := range []struct {
		name     string
		fault    error
		releases int
		syncs    int
		want     []error
	}{
		{"unregister", nil, 2, 1, []error{unreg1, unreg2}},
		{"register", registerErr, 0, 0, []error{registerErr, unreg1}},
		{"post", postErr, 1, 0, []error{postErr, release1, unreg1, unreg2}},
		{"poll", pollErr, 2, 0, []error{pollErr, release1, release2, unreg1, unreg2}},
		{"cancel", context.Canceled, 2, 0, []error{context.Canceled, release1, release2, unreg1, unreg2}},
		{"sync", syncErr, 2, 1, []error{syncErr, release1, release2, unreg1, unreg2}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			eng := &fakeEngine{unregisterErrs: map[int]error{1: unreg1, 2: unreg2}}
			if tt.fault != nil {
				eng.releaseErrs = map[int]error{1: release1, 2: release2}
			}
			if tt.fault == syncErr {
				eng.syncErr = syncErr
			}
			eng.registerFn = func(call int, _ []vmmarena.Range, _ weightipc.MemType, _ int) error {
				if call == 2 && tt.fault == registerErr {
					return registerErr
				}
				return nil
			}
			eng.postReadFn = func(call int, _ string, _ []weightipc.TransferRange) ([]pollStep, error) {
				if call == 2 {
					switch tt.fault {
					case postErr:
						return nil, postErr
					case pollErr:
						return []pollStep{{err: pollErr}}, nil
					case context.Canceled:
						cancel()
					}
				}
				return nil, nil
			}
			r, err := weightxfer.NewRunner(eng, 0)
			if err != nil {
				t.Fatal(err)
			}
			res, err := r.Transfer(ctx, "donor", makeTwoGroupPlan(), weightxfer.TransferOptions{})
			if res != nil || r.Healthy() {
				t.Errorf("Transfer = %+v, %v, healthy=%v, want nil result and unhealthy runner", res, err, r.Healthy())
			}
			for _, want := range tt.want {
				if !errors.Is(err, want) || !errors.Is(r.LastError(), want) {
					t.Errorf("Transfer = %v, LastError = %v, want both to include %v", err, r.LastError(), want)
				}
			}
			if eng.syncCalls != tt.syncs || eng.releaseCalls != tt.releases || eng.activeHandles != 0 || eng.doubleReleases != 0 || eng.activeRegs != 0 {
				t.Errorf("events = %v, want %d releases and %d syncs with no leaked resources", eng.events, tt.releases, tt.syncs)
			}
			want := []string{"unregister:2", "unregister:1"}
			if tt.fault == registerErr {
				want = want[1:]
			}
			if n := len(eng.events); n < len(want) || !slices.Equal(eng.events[n-len(want):], want) {
				t.Errorf("events = %v, want suffix %v", eng.events, want)
			}
		})
	}
}

func TestTransferChecksumNames(t *testing.T) {
	key := [2]weightipc.MemType{weightipc.MemTypeVRAM, weightipc.MemTypeVRAM}
	for _, tt := range []struct {
		name, tensor string
		change       func(*weightipc.TransferPlan)
	}{
		{"unknown", "typo", nil},
		{"empty plan", "absent", func(p *weightipc.TransferPlan) { p.Groups = nil }},
		{"zero size", "w0", func(p *weightipc.TransferPlan) { p.Groups[key][0].NBytes = 0 }},
		{"duplicate", "meta", func(p *weightipc.TransferPlan) { p.Groups[key][0].Name = "meta" }},
		{"empty name", "", func(p *weightipc.TransferPlan) { p.Groups[key][0].Name = "" }},
	} {
		t.Run(tt.name, func(t *testing.T) {
			eng := &fakeEngine{}
			r, err := weightxfer.NewRunner(eng, 0)
			if err != nil {
				t.Fatal(err)
			}
			plan := makeTwoGroupPlan()
			if tt.change != nil {
				tt.change(plan)
			}
			want := map[string]uint32{tt.tensor: 0}
			if tt.name == "unknown" {
				want["w1"] = 0
			}
			_, err = r.Transfer(t.Context(), "donor", plan, weightxfer.TransferOptions{
				ExpectedChecksums: want,
				Reader: func(tr weightipc.TransferRange) (io.ReadCloser, error) {
					t.Errorf("unexpected checksum read for %q", tr.Name)
					return io.NopCloser(bytes.NewReader(nil)), nil
				},
			})
			if err == nil || !strings.Contains(err.Error(), tt.tensor) {
				t.Errorf("Transfer = %v, want error naming %q", err, tt.tensor)
			}
			if len(eng.events) != 0 {
				t.Errorf("unexpected engine calls: %v", eng.events)
			}
		})
	}
}

type checksumReader struct {
	io.Reader
	closeErr error
	closes   int
}

func (r *checksumReader) Close() error {
	r.closes++
	return r.closeErr
}

func TestTransferChecksumCleanup(t *testing.T) {
	readErr := errors.New("read")
	closeErr := errors.New("close")
	unregErr := errors.New("unregister")
	for _, tt := range []struct {
		name string
		read io.Reader
	}{
		{"read", iotest.ErrReader(readErr)},
		{"mismatch", bytes.NewReader([]byte{1})},
	} {
		t.Run(tt.name, func(t *testing.T) {
			eng := &fakeEngine{unregisterErrs: map[int]error{1: unregErr}}
			r, err := weightxfer.NewRunner(eng, 0)
			if err != nil {
				t.Fatal(err)
			}
			rc := &checksumReader{Reader: tt.read, closeErr: closeErr}
			_, err = r.Transfer(t.Context(), "donor", makeTwoGroupPlan(), weightxfer.TransferOptions{
				ExpectedChecksums: map[string]uint32{"w0": 0},
				Reader: func(weightipc.TransferRange) (io.ReadCloser, error) {
					return rc, nil
				},
			})
			if rc.closes != 1 || !errors.Is(err, closeErr) || !errors.Is(err, unregErr) || !errors.Is(r.LastError(), closeErr) {
				t.Fatalf("Transfer = %v, LastError = %v, closes = %d, want both cleanup errors and one close", err, r.LastError(), rc.closes)
			}
			var mismatch *weightxfer.ChecksumMismatchError
			if tt.name == "read" && !errors.Is(err, readErr) || tt.name == "mismatch" && !errors.As(err, &mismatch) {
				t.Fatalf("Transfer = %v, want %s error", err, tt.name)
			}
		})
	}
}

func TestTransferRecovery(t *testing.T) {
	unregErr := errors.New("unregister")
	eng := &fakeEngine{unregisterErrs: map[int]error{1: unregErr}}
	r, err := weightxfer.NewRunner(eng, 0)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := r.Transfer(t.Context(), "donor", makeTwoGroupPlan(), weightxfer.TransferOptions{}); !errors.Is(err, unregErr) {
		t.Fatalf("Transfer = %v, want %v", err, unregErr)
	}
	if _, err := r.Transfer(t.Context(), "donor", &weightipc.TransferPlan{}, weightxfer.TransferOptions{}); err != nil {
		t.Fatal(err)
	}
	if r.Healthy() {
		t.Fatal("empty transfer restored health")
	}
	res, err := r.Transfer(t.Context(), "donor", makeTwoGroupPlan(), weightxfer.TransferOptions{
		ExpectedChecksums: map[string]uint32{"w0": 0},
		Reader: func(tr weightipc.TransferRange) (io.ReadCloser, error) {
			if r.Healthy() {
				t.Error("health restored before verification and cleanup")
			}
			if tr.Name != "w0" {
				t.Errorf("unexpected tensor %q", tr.Name)
			}
			return io.NopCloser(bytes.NewReader(make([]byte, tr.NBytes))), nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if res.VerifiedTensors != 1 || !r.Healthy() || r.LastError() != nil {
		t.Fatalf("result = %+v, last error = %v", res, r.LastError())
	}
}
