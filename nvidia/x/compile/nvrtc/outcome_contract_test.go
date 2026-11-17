package nvrtc_test

import (
	"bytes"
	"context"
	"crypto/ed25519"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"reflect"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda/kernel"
)

type outcomeSource struct {
	artifact func(context.Context) (io.ReadCloser, int64, error)
	receipt  func(context.Context) ([]byte, error)
	proof    func(context.Context, string, string) (io.ReadCloser, error)
}

func (s *outcomeSource) FetchArtifact(ctx context.Context, _ string) (io.ReadCloser, int64, error) {
	if s.artifact == nil {
		return nil, 0, nvrtc.ErrRemoteNotFound
	}
	return s.artifact(ctx)
}
func (s *outcomeSource) FetchReceipt(ctx context.Context, _ string) ([]byte, error) {
	if s.receipt == nil {
		return nil, nvrtc.ErrRemoteNotFound
	}
	return s.receipt(ctx)
}
func (*outcomeSource) PublishArtifact(context.Context, string, []byte) error { return nil }
func (*outcomeSource) PublishReceipt(context.Context, string, []byte) error  { return nil }
func (s *outcomeSource) FetchProof(ctx context.Context, kind, key string) (io.ReadCloser, error) {
	if s.proof != nil {
		return s.proof(ctx, kind, key)
	}
	return nil, nvrtc.ErrUntrustedSource
}

type outcomeReader struct {
	io.Reader
	readErr, closeErr error
	read, close       func()
	reads, closes     int
}

func (r *outcomeReader) Read(p []byte) (int, error) {
	r.reads++
	if r.read != nil {
		r.read()
	}
	if r.readErr != nil {
		return 0, r.readErr
	}
	return r.Reader.Read(p)
}
func (r *outcomeReader) Close() error {
	r.closes++
	if r.close != nil {
		r.close()
	}
	return r.closeErr
}

func checkOutcome(t *testing.T, err error, want []error, outage bool) {
	t.Helper()
	if err == nil {
		t.Fatal("failed operation returned no error")
	}
	for _, target := range want {
		if !errors.Is(err, target) {
			t.Errorf("error %v does not retain %v", err, target)
		}
	}
	if errors.Is(err, nvrtc.ErrRemoteUnavailable) != outage {
		t.Errorf("outage=%t, want %t: %v", errors.Is(err, nvrtc.ErrRemoteUnavailable), outage, err)
	}
}

func TestOutcomeCompilerTarget(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	c, err := nvrtc.New(nvrtc.Config{RootDir: root})
	if err != nil {
		t.Fatal(err)
	}
	a := nvrtc.NewNVRTCAdapter(c)
	id := nvrtc.CacheCompilerIdentity{TargetArch: "sm_90", OutputKind: nvrtc.OutputPTX}
	art := newTestArtifact(t, "k", "sm_100")
	checkOutcome(t, a.Store(ctx, "input", id, art), []error{nvrtc.ErrIncompatibleTarget}, false)
	got, err := a.GetOrCompile(ctx, "input", id, func(context.Context) (*kernel.Artifact, nvrtc.ToolProvenance, error) {
		return art, nvrtc.ToolProvenance{}, nil
	})
	if got != nil {
		t.Fatal("incompatible compile returned an artifact")
	}
	checkOutcome(t, err, []error{nvrtc.ErrIncompatibleTarget}, false)
	key := nvrtc.CompilerCacheKey("input", id)
	if _, err := os.Stat(filepath.Join(root, "manifests", key+".manifest")); !os.IsNotExist(err) {
		t.Fatalf("incompatible Store published: %v", err)
	}

	art = newTestArtifact(t, "k", id.TargetArch)
	if err := a.Store(ctx, "input", id, art); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(root, "artifacts", key+"-"+art.Digest()+".artifact")
	spec := art.Spec()
	spec.Target = "sm_100"
	wrong, err := kernel.NewArtifactFromSpec(spec)
	if err != nil {
		t.Fatal(err)
	}
	data, err := nvrtc.MarshalArtifact(wrong)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatal(err)
	}
	fresh, err := nvrtc.New(nvrtc.Config{RootDir: root})
	if err != nil {
		t.Fatal(err)
	}
	got, hit, err := nvrtc.NewNVRTCAdapter(fresh).Lookup(ctx, "input", id)
	if got != nil || hit {
		t.Fatal("incompatible persisted metadata admitted")
	}
	checkOutcome(t, err, []error{nvrtc.ErrCorruptArtifact, nvrtc.ErrIncompatibleTarget}, false)
}

func TestOutcomeRemoteArtifact(t *testing.T) {
	transport, cleanup := errors.New("transport fixture"), errors.New("close fixture")
	for _, tc := range []struct {
		name                                                                                               string
		fetch, read, close                                                                                 error
		nilReader, advertisedLimit, streamedLimit, cancelRead, cancelClose, deadline, malformed, untrusted bool
		want                                                                                               []error
		outage                                                                                             bool
	}{
		{name: "fetch", fetch: transport, nilReader: true, want: []error{transport}, outage: true},
		{name: "fetch reader and close", fetch: transport, close: cleanup, want: []error{transport, cleanup}, outage: true},
		{name: "read", read: transport, want: []error{transport}, outage: true},
		{name: "truncated transport", read: io.ErrUnexpectedEOF, want: []error{io.ErrUnexpectedEOF}, outage: true},
		{name: "close", close: cleanup, want: []error{cleanup}, outage: true},
		{name: "read and close", read: transport, close: cleanup, want: []error{transport, cleanup}, outage: true},
		{name: "nil stream", nilReader: true, outage: true},
		{name: "remote missing", fetch: nvrtc.ErrRemoteNotFound, nilReader: true, want: []error{nvrtc.ErrNotFound, nvrtc.ErrRemoteNotFound}},
		{name: "provider missing", fetch: nvrtc.ErrNotFound, nilReader: true, want: []error{nvrtc.ErrNotFound}},
		{name: "missing and close", fetch: nvrtc.ErrRemoteNotFound, close: cleanup, want: []error{nvrtc.ErrNotFound, nvrtc.ErrRemoteNotFound, cleanup}},
		{name: "provider limit", fetch: nvrtc.ErrDownloadLimitExceeded, nilReader: true, want: []error{nvrtc.ErrDownloadLimitExceeded}},
		{name: "advertised limit", advertisedLimit: true, want: []error{nvrtc.ErrDownloadLimitExceeded}},
		{name: "limit and close", advertisedLimit: true, close: cleanup, want: []error{nvrtc.ErrDownloadLimitExceeded, cleanup}},
		{name: "stream limit", streamedLimit: true, want: []error{nvrtc.ErrDownloadLimitExceeded}},
		{name: "provider corruption", fetch: nvrtc.ErrCorruptArtifact, nilReader: true, want: []error{nvrtc.ErrCorruptArtifact}},
		{name: "corrupt decode", malformed: true, want: []error{nvrtc.ErrCorruptArtifact}},
		{name: "provider untrusted", fetch: nvrtc.ErrUntrustedSource, nilReader: true, want: []error{nvrtc.ErrUntrustedSource}},
		{name: "provider incompatible", fetch: nvrtc.ErrIncompatibleTarget, nilReader: true, want: []error{nvrtc.ErrIncompatibleTarget}},
		{name: "provider unqualified", fetch: nvrtc.ErrUnqualifiedOutcome, nilReader: true, want: []error{nvrtc.ErrUnqualifiedOutcome}},
		{name: "provider unavailable", fetch: fmt.Errorf("provider: %w", nvrtc.ErrRemoteUnavailable), nilReader: true, want: []error{nvrtc.ErrRemoteUnavailable}, outage: true},
		{name: "proof untrusted", untrusted: true, want: []error{nvrtc.ErrUntrustedSource}},
		{name: "provider cancellation", read: fmt.Errorf("provider: %w", context.Canceled), want: []error{context.Canceled}},
		{name: "cancel read retains error", read: transport, cancelRead: true, close: cleanup, want: []error{context.Canceled, transport, cleanup}},
		{name: "cancel close after bytes", cancelClose: true, want: []error{context.Canceled}},
		{name: "real deadline", deadline: true, want: []error{context.DeadlineExceeded}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			if tc.deadline {
				var stop context.CancelFunc
				ctx, stop = context.WithTimeout(ctx, 20*time.Millisecond)
				defer stop()
			}
			art := newTestArtifact(t, "k", "sm_90")
			data, err := nvrtc.MarshalArtifact(art)
			if err != nil {
				t.Fatal(err)
			}
			limit := int64(len(data) + 1)
			if tc.malformed {
				data = []byte("{")
			}
			if tc.streamedLimit {
				data = bytes.Repeat([]byte("x"), int(limit)+1)
			}
			r := &outcomeReader{Reader: bytes.NewReader(data), readErr: tc.read, closeErr: tc.close}
			if tc.cancelRead {
				r.read = cancel
			}
			if tc.cancelClose {
				r.close = cancel
			}
			if tc.deadline {
				r.read = func() { <-ctx.Done(); r.readErr = ctx.Err() }
			}
			calls := 0
			s := &outcomeSource{artifact: func(context.Context) (io.ReadCloser, int64, error) {
				calls++
				if tc.nilReader {
					return nil, 0, tc.fetch
				}
				size := int64(-1)
				if tc.advertisedLimit {
					size = limit + 1
				}
				return r, size, tc.fetch
			}}
			cfg := nvrtc.Config{RootDir: t.TempDir(), Remote: s, MaxRemoteDownloadBytes: limit}
			if tc.untrusted {
				cfg.Trust = nvrtc.TrustPolicy{RequireSigned: true, Signers: map[string]ed25519.PublicKey{"fixture": bytes.Repeat([]byte{7}, ed25519.PublicKeySize)}}
			}
			c, err := nvrtc.New(cfg)
			if err != nil {
				t.Fatal(err)
			}
			got, err := c.GetArtifact(ctx, "artifact")
			if got != nil {
				t.Fatal("failed remote fetch returned an artifact")
			}
			checkOutcome(t, err, tc.want, tc.outage)
			// A real deadline can expire before GetArtifact acquires a reader.
			// In that case no reader is owned, and no Close is due.
			fetched := calls
			if fetched != 1 && !(tc.deadline && fetched == 0 && errors.Is(ctx.Err(), context.DeadlineExceeded)) {
				t.Fatalf("FetchArtifact calls=%d, want one fetch or deadline before acquisition", fetched)
			}
			wantClose := 1
			if tc.nilReader || fetched == 0 {
				wantClose = 0
			}
			if r.closes != wantClose {
				t.Errorf("Close calls=%d want %d", r.closes, wantClose)
			}
			if (tc.fetch != nil || tc.advertisedLimit) && r.reads != 0 {
				t.Error("read a rejected stream")
			}
			// A failed fetch must not populate either memory or disk. Query
			// with a fresh context and a source that now reports a miss.
			s.artifact = func(context.Context) (io.ReadCloser, int64, error) {
				calls++
				return nil, 0, nvrtc.ErrRemoteNotFound
			}
			if got, err := c.GetArtifact(context.Background(), "artifact"); got != nil || !errors.Is(err, nvrtc.ErrNotFound) || calls != fetched+1 {
				t.Fatalf("failed fetch was cached: got=%v err=%v calls=%d", got, err, calls)
			}
			fresh, err := nvrtc.New(nvrtc.Config{RootDir: cfg.RootDir})
			if err != nil {
				t.Fatal(err)
			}
			if got, err := fresh.GetArtifact(context.Background(), "artifact"); got != nil || !errors.Is(err, nvrtc.ErrNotFound) {
				t.Fatalf("failed fetch persisted: %v", err)
			}
		})
	}
}

func TestOutcomeRemoteReceipt(t *testing.T) {
	cause := &os.PathError{Op: "fixture fetch", Path: "in-process", Err: errors.New("provider failed")}
	policy := nvrtc.SearchPolicyID{Strategy: "beam", ScoringEpoch: "outcome"}
	receipt := &nvrtc.SearchReceipt{PolicyID: policy, WorkloadKey: "work", CandidateID: "candidate", ArtifactKey: "artifact"}
	valid, err := json.Marshal(receipt)
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name                                    string
		err                                     error
		cancel, malformed, untrusted, oversized bool
		want                                    []error
		outage                                  bool
	}{
		{name: "fetch identity", err: cause, want: []error{cause}, outage: true},
		{name: "remote missing", err: nvrtc.ErrRemoteNotFound, want: []error{nvrtc.ErrNotFound, nvrtc.ErrRemoteNotFound}},
		{name: "provider size", err: nvrtc.ErrDownloadLimitExceeded, want: []error{nvrtc.ErrDownloadLimitExceeded}},
		{name: "actual size", oversized: true, want: []error{nvrtc.ErrDownloadLimitExceeded}},
		{name: "provider corruption", err: nvrtc.ErrCorruptReceipt, want: []error{nvrtc.ErrCorruptReceipt}},
		{name: "decode corruption", malformed: true, want: []error{nvrtc.ErrCorruptReceipt}},
		{name: "provider untrusted", err: nvrtc.ErrUntrustedSource, want: []error{nvrtc.ErrUntrustedSource}},
		{name: "proof untrusted", untrusted: true, want: []error{nvrtc.ErrUntrustedSource}},
		{name: "provider deadline", err: fmt.Errorf("provider: %w", context.DeadlineExceeded), want: []error{context.DeadlineExceeded}},
		{name: "cancel retains error", err: cause, cancel: true, want: []error{context.Canceled, cause}},
		{name: "late cancellation", cancel: true, want: []error{context.Canceled}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			calls := 0
			s := &outcomeSource{receipt: func(context.Context) ([]byte, error) {
				calls++
				if tc.cancel {
					cancel()
				}
				if tc.malformed {
					return []byte("{"), tc.err
				}
				if tc.oversized {
					return bytes.Repeat([]byte("x"), len(valid)+2), tc.err
				}
				return valid, tc.err
			}}
			cfg := nvrtc.Config{RootDir: t.TempDir(), Remote: s, MaxRemoteDownloadBytes: int64(len(valid) + 1)}
			if tc.untrusted {
				cfg.Trust = nvrtc.TrustPolicy{RequireSigned: true, Signers: map[string]ed25519.PublicKey{"fixture": bytes.Repeat([]byte{7}, ed25519.PublicKeySize)}}
			}
			c, err := nvrtc.New(cfg)
			if err != nil {
				t.Fatal(err)
			}
			got, err := c.GetReceipt(ctx, policy, "work")
			if got != nil {
				t.Fatal("failed remote receipt returned a value")
			}
			checkOutcome(t, err, tc.want, tc.outage)
			if errors.Is(err, cause) {
				var pe *os.PathError
				if !errors.As(err, &pe) || pe != cause {
					t.Error("provider error type/identity lost")
				}
			}
			s.receipt = func(context.Context) ([]byte, error) { calls++; return nil, nvrtc.ErrRemoteNotFound }
			if got, err := c.GetReceipt(context.Background(), policy, "work"); got != nil || !errors.Is(err, nvrtc.ErrNotFound) || calls != 2 {
				t.Fatalf("failed receipt cached: got=%v err=%v calls=%d", got, err, calls)
			}
			fresh, err := nvrtc.New(nvrtc.Config{RootDir: cfg.RootDir})
			if err != nil {
				t.Fatal(err)
			}
			if got, err := fresh.GetReceipt(context.Background(), policy, "work"); got != nil || !errors.Is(err, nvrtc.ErrNotFound) {
				t.Fatalf("failed receipt persisted: %v", err)
			}
		})
	}
}

func TestOutcomeCloseKeepsLocalPublication(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	art := newTestArtifact(t, "k", "sm_90")
	localData, err := nvrtc.MarshalArtifact(art)
	if err != nil {
		t.Fatal(err)
	}
	var indented bytes.Buffer
	if err := json.Indent(&indented, localData, "", " "); err != nil {
		t.Fatal(err)
	}
	remoteData := indented.Bytes()
	closeErr := errors.New("close failed after local publication")
	var c *nvrtc.Cache
	var publishErr error
	r := &outcomeReader{Reader: bytes.NewReader(remoteData), closeErr: closeErr, close: func() { publishErr = c.PutArtifact(ctx, art.Digest(), art) }}
	s := &outcomeSource{artifact: func(context.Context) (io.ReadCloser, int64, error) { return r, int64(len(remoteData)), nil }}
	root := t.TempDir()
	c, err = nvrtc.New(nvrtc.Config{RootDir: root, Remote: s})
	if err != nil {
		t.Fatal(err)
	}
	done := make(chan struct{})
	var got *kernel.Artifact
	var fetchErr error
	go func() { defer close(done); got, fetchErr = c.GetArtifact(ctx, art.Digest()) }()
	select {
	case <-done:
	case <-ctx.Done():
		t.Fatal("Reader.Close callback blocked on publication mutex")
	}
	if got != nil || publishErr != nil || r.closes != 1 {
		t.Fatalf("got=%v publication=%v close calls=%d", got, publishErr, r.closes)
	}
	checkOutcome(t, fetchErr, []error{closeErr}, true)
	data, err := os.ReadFile(filepath.Join(root, "artifacts", art.Digest()+".artifact"))
	if err != nil || !bytes.Equal(data, localData) {
		t.Fatalf("failed remote overwrote local publication: %v", err)
	}
	fresh, err := nvrtc.New(nvrtc.Config{RootDir: root})
	if err != nil {
		t.Fatal(err)
	}
	for _, reader := range []*nvrtc.Cache{c, fresh} {
		if got, err := reader.GetArtifact(context.Background(), art.Digest()); err != nil || !reflect.DeepEqual(got, art) {
			t.Fatalf("local publication lost: %v", err)
		}
	}
}

func TestOutcomeRemoteSuccess(t *testing.T) {
	for _, kind := range []string{nvrtc.RemoteArtifact, nvrtc.RemoteReceipt} {
		t.Run(kind, func(t *testing.T) {
			ctx := context.Background()
			art := newTestArtifact(t, "k", "sm_90")
			policy := nvrtc.SearchPolicyID{Strategy: "beam", ScoringEpoch: "outcome"}
			receipt := &nvrtc.SearchReceipt{PolicyID: policy, WorkloadKey: "work", CandidateID: "candidate", ArtifactKey: art.Digest()}
			key := art.Digest()
			var data []byte
			var err error
			if kind == nvrtc.RemoteReceipt {
				key = nvrtc.SearchReceiptKey(policy, "work")
				data, err = nvrtc.MarshalReceipt(receipt)
			} else {
				data, err = nvrtc.MarshalArtifact(art)
			}
			if err != nil {
				t.Fatal(err)
			}
			private := ed25519.NewKeyFromSeed(bytes.Repeat([]byte{11}, ed25519.SeedSize))
			proof, err := nvrtc.SignRemoteProof(kind, key, "fixture", "signer", data, private)
			if err != nil {
				t.Fatal(err)
			}
			body := &outcomeReader{Reader: bytes.NewReader(data)}
			proofBody := &outcomeReader{Reader: bytes.NewReader(proof)}
			fetches, proofs := 0, 0
			s := &outcomeSource{
				artifact: func(context.Context) (io.ReadCloser, int64, error) { fetches++; return body, int64(len(data)), nil },
				receipt:  func(context.Context) ([]byte, error) { fetches++; return data, nil },
				proof:    func(context.Context, string, string) (io.ReadCloser, error) { proofs++; return proofBody, nil },
			}
			cfg := nvrtc.Config{RootDir: t.TempDir(), Remote: s, Trust: nvrtc.TrustPolicy{RequireSigned: true, AllowedOrigins: []string{"fixture"}, Signers: map[string]ed25519.PublicKey{"signer": private.Public().(ed25519.PublicKey)}}}
			c, err := nvrtc.New(cfg)
			if err != nil {
				t.Fatal(err)
			}
			lookup := func(c *nvrtc.Cache) {
				if kind == nvrtc.RemoteArtifact {
					got, err := c.GetArtifact(ctx, key)
					if err != nil || !reflect.DeepEqual(got, art) {
						t.Fatalf("artifact positive: %v", err)
					}
				} else {
					got, err := c.GetReceipt(ctx, policy, "work")
					if err != nil || !reflect.DeepEqual(got, receipt) {
						t.Fatalf("receipt positive: %v", err)
					}
				}
			}
			lookup(c)
			lookup(c)
			if fetches != 1 || proofs != 1 || proofBody.closes != 1 {
				t.Fatalf("fetches=%d proofs=%d proof closes=%d", fetches, proofs, proofBody.closes)
			}
			if kind == nvrtc.RemoteArtifact && body.closes != 1 {
				t.Fatalf("artifact closes=%d", body.closes)
			}
			fresh, err := nvrtc.New(nvrtc.Config{RootDir: cfg.RootDir})
			if err != nil {
				t.Fatal(err)
			}
			lookup(fresh)
		})
	}
}
