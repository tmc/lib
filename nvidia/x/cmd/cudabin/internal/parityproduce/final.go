package parityproduce

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"time"

	"github.com/tmc/lib/nvidia/x/cmd/cudabin/internal/parityrun"
	"github.com/tmc/lib/nvidia/x/host/receipt"
)

// Receipt builds the receipt from the skeleton and the full bundle in
// Out: receipt.RecordParity grades every case, refutes lists every
// discriminating FAIL in case order, and the device-parity check carries
// the gate digest. The receipt is validated, and no string in it may name
// this host (SLICE1 §20.2).
func (p *Producer) Receipt() (*receipt.Receipt, error) {
	sk, err := p.Skeleton()
	if err != nil {
		return nil, err
	}
	data, err := json.Marshal(sk)
	if err != nil {
		return nil, err
	}
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	var r receipt.Receipt
	if err := dec.Decode(&r); err != nil {
		return nil, fmt.Errorf("skeleton: %w", err)
	}
	if r.Parity == nil {
		return nil, fmt.Errorf("spec has no receipt.parity section")
	}
	r.CreatedAt = time.Now().UTC().Format(time.RFC3339)

	b := &receipt.Bundle{Dir: filepath.Join(p.opts.Out, "blobs")}
	if err := receipt.RecordParity(&r, b); err != nil {
		return nil, fmt.Errorf("record parity: %w", err)
	}
	r.Parity.Refutes = nil
	for _, c := range r.Parity.Cases {
		if c.Verdict == receipt.Fail && c.Discriminating {
			r.Parity.Refutes = append(r.Parity.Refutes, c.ID)
		}
	}
	if err := receipt.RecordParity(&r, b); err != nil {
		return nil, fmt.Errorf("record parity: %w", err)
	}

	tool, err := toolDigest()
	if err != nil {
		return nil, err
	}
	check := receipt.Check{Name: receipt.CheckDeviceParity, Tool: "cudabin", ToolSHA256: tool, Verdict: receipt.Fail}
	switch r.Parity.Verdict {
	case receipt.ParityPass:
		check.Verdict = receipt.Pass
	case receipt.ParityWithheld:
		check.Detail = "withheld: " + r.Parity.Reason
	}
	r.Checks = []receipt.Check{check}
	r.Verdict = check.Verdict
	if r.Checks[0].DefinitionDigest, err = receipt.ParityGateDigest(&r); err != nil {
		return nil, err
	}

	id, err := parityrun.HostIdentity()
	if err != nil {
		return nil, err
	}
	if err := receipt.ResidualCheck(&r, id); err != nil {
		return nil, fmt.Errorf("receipt: %w", err)
	}
	if err := r.Validate(); err != nil {
		return nil, fmt.Errorf("receipt: %w", err)
	}
	return &r, nil
}

// WriteReceipt ships the bundle-sourced oracle programs, builds the
// receipt and writes it to Out/receipt.json, making Out a full bundle.
func (p *Producer) WriteReceipt() (*receipt.Receipt, error) {
	if err := p.shipPrograms(); err != nil {
		return nil, err
	}
	r, err := p.Receipt()
	if err != nil {
		return nil, err
	}
	data, err := r.MarshalIndent()
	if err != nil {
		return nil, err
	}
	if _, err := receipt.Parse(data); err != nil {
		return nil, fmt.Errorf("receipt does not parse back: %w", err)
	}
	return r, os.WriteFile(filepath.Join(p.opts.Out, "receipt.json"), data, 0o644)
}

// toolDigest returns the digest of the running executable.
func toolDigest() (string, error) {
	exe, err := os.Executable()
	if err != nil {
		return "", err
	}
	data, err := os.ReadFile(exe)
	if err != nil {
		return "", err
	}
	return parityrun.Digest(data), nil
}
