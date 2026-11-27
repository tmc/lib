package kernelfuzz

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"

	"github.com/tmc/lib/nvidia/x/host/receipt"
)

// LedgerSealNamespace separates promotion seals from other SSH signatures.
const LedgerSealNamespace = "cudavet-planned-optimizer-ledger-v1"

// LedgerSeal identifies a detached signature and the operator's independent
// trust policy. The principal must be authorized to approve planned promotion.
type LedgerSeal struct {
	Signature      string
	AllowedSigners string
	Principal      string
}

// BestAcceptedSealed selects the best planned acceptance from an exact ledger
// snapshot signed by an independent promotion authority. The seal attests all
// recorded planned acceptances in that snapshot, including their site evidence.
// The resulting entry does not carry authority to append another attempt.
func BestAcceptedSealed(ctx context.Context, path string, seal LedgerSeal) (HillClimbEntry, bool, error) {
	e, _, ok, err := BestAcceptedSealedSnapshot(ctx, path, seal)
	return e, ok, err
}

// BestAcceptedSealedSnapshot also returns the digest of the exact verified ledger bytes.
func BestAcceptedSealedSnapshot(ctx context.Context, path string, seal LedgerSeal) (HillClimbEntry, string, bool, error) {
	if seal.Signature == "" || seal.AllowedSigners == "" || seal.Principal == "" {
		return HillClimbEntry{}, "", false, errors.New("ledger seal requires a signature, trusted allowed-signers file and principal")
	}
	data, err := readLedgerSnapshot(path)
	if err != nil {
		return HillClimbEntry{}, "", false, err
	}
	cmd := exec.CommandContext(ctx, "/usr/bin/ssh-keygen", "-Y", "verify", "-f", seal.AllowedSigners,
		"-I", seal.Principal, "-n", LedgerSealNamespace, "-s", seal.Signature)
	cmd.Stdin = bytes.NewReader(data)
	if err := cmd.Run(); err != nil {
		return HillClimbEntry{}, "", false, fmt.Errorf("verify planned optimizer ledger seal: %w", err)
	}
	all, err := readLedger(bytes.NewReader(data))
	if err != nil {
		return HillClimbEntry{}, "", false, err
	}
	var eligible []HillClimbEntry
	for _, e := range all {
		if e.Verdict != Accepted || e.Optimizer == nil || !e.Optimizer.planned() ||
			e.Optimizer.SiteWindow == nil || !e.Optimizer.SiteWindow.Valid() {
			continue
		}
		e.siteWindowDigest = e.siteAcceptanceDigest()
		eligible = append(eligible, e)
	}
	e, ok := BestAccepted(eligible)
	e.siteWindowDigest = ""
	return e, receipt.DigestBytes(data), ok, nil
}

func readLedgerSnapshot(path string) ([]byte, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	if err := lockLedger(f, false); err != nil {
		return nil, err
	}
	const maxLedger = 64 << 20
	data, err := io.ReadAll(io.LimitReader(f, maxLedger+1))
	if err != nil {
		return nil, err
	}
	if len(data) > maxLedger {
		return nil, errors.New("sealed ledger exceeds 64 MiB")
	}
	return data, nil
}
