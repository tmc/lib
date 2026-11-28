package hotswap

import (
	"context"
	"errors"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/receipt"
)

func TestPushWithAdmissionPublishesExactReceiptIdentity(t *testing.T) {
	const ptx = ".version 7.0\n.target sm_70\n.address_size 64\n.visible .entry entry() { ret; }"
	original, candidate := []byte("original image"), []byte("candidate image")
	owner := &serviceKernel{raw: 1}
	loader := &serviceLoader{kernel: owner, compile: func(_ context.Context, s Source) (*Compilation, error) {
		image := original
		if s.Code == "candidate" {
			image = candidate
		}
		return NewCompilationWithCUBIN(ptx, "key", s.Entry, image), nil
	}}
	s, leases := testService(t, loader)
	ConfigureCubinVet(s, CubinVetConfig{Skip: true})
	ctx := context.Background()
	registerService(t, s)
	defer func() {
		if err := s.Close(ctx); err != nil {
			t.Error(err)
		}
	}()
	if _, err := s.SetCheck("kernel", CheckConfig{Checker: func(context.Context, State) error { return nil }}, "app"); err != nil {
		t.Fatal(err)
	}
	source := Source{Code: "candidate", Entry: "entry"}
	receiptID := receipt.DigestBytes([]byte("approved receipt"))
	appCheck := func(_ context.Context, c AdmissionCandidate) (string, error) {
		if c.Baseline.CUBINSHA256 != receipt.DigestBytes(original) || c.Baseline.Entry != "entry" ||
			c.Entry != "entry" || receipt.DigestBytes(c.CUBIN) != receipt.DigestBytes(candidate) {
			t.Fatalf("unexpected admission identity %+v", c)
		}
		return receiptID, nil
	}
	if _, err := s.PushWithAdmission(ctx, "kernel", source, "rejected", func(context.Context, AdmissionCandidate) (string, error) {
		return "", errors.New("not authorized")
	}); !errors.Is(err, ErrAdmission) {
		t.Fatalf("rejected candidate = %v, want ErrAdmission", err)
	}
	if loader.loads != 1 || len(*leases) != 1 {
		t.Fatalf("rejected candidate took a load or lease, loads=%d leases=%d", loader.loads, len(*leases))
	}

	if _, err := s.PushWithAdmission(ctx, "kernel", source, "stale", func(ctx context.Context, c AdmissionCandidate) (string, error) {
		if _, err := s.SetCompileFlags("kernel", nil, "changed while checking"); err != nil {
			return "", err
		}
		return appCheck(ctx, c)
	}); !errors.Is(err, ErrAdmission) {
		t.Fatalf("stale baseline = %v, want ErrAdmission", err)
	}
	if loader.loads != 1 || len(*leases) != 1 {
		t.Fatalf("stale candidate took a load or lease, loads=%d leases=%d", loader.loads, len(*leases))
	}

	loader.kernel = &serviceKernel{raw: 2}
	pushed, err := s.PushWithAdmission(ctx, "kernel", source, "accepted", appCheck)
	if err != nil || !pushed.Published || pushed.State.ReceiptSHA256 != receiptID ||
		pushed.State.CUBINSHA256 != receipt.DigestBytes(candidate) {
		t.Fatalf("accepted push = %+v, err=%v", pushed, err)
	}
	reverted, err := s.Revert(ctx, "kernel", "revert")
	if err != nil || reverted.ReceiptSHA256 != "" || reverted.CUBINSHA256 != receipt.DigestBytes(original) {
		t.Fatalf("reverted state = %+v, err=%v", reverted, err)
	}
	state, err := s.Select(ctx, "kernel", pushed.State.Version, "restore")
	if err != nil || state.ReceiptSHA256 != receiptID || state.CUBINSHA256 != receipt.DigestBytes(candidate) {
		t.Fatalf("reselected state = %+v, err=%v", state, err)
	}
}
