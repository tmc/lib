package httpapi

import (
	"context"
	"errors"
	"fmt"
	"reflect"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/compile/hotswap"
	"github.com/tmc/lib/nvidia/x/host/receipt"
	"github.com/tmc/lib/nvidia/x/obs/diag/kernelcheck"
)

// AdmissionGate checks uploaded receipt evidence and host static safety before
// a candidate can load. Authorize must accept only receipt digests obtained
// from a trusted evidence producer: kernelreceipt/v0 is unsigned.
type AdmissionGate struct {
	// Authorize receives the SHA-256 digest of Receipt.MarshalIndent.
	Authorize func(context.Context, string) error
	// LaunchContract returns the application-owned launch contract for the
	// current kernel state. A receipt must describe this exact contract.
	LaunchContract func(context.Context, hotswap.State) (receipt.LaunchContract, error)
	Static         kernelcheck.Checker
	// SASS can supply a trusted disassembly by CUBIN digest on hosts without
	// a native decoder or nvdisasm. The checker rechecks its instruction bytes.
	SASS func(cubinSHA256 string) string
}

type admittingService interface {
	PushWithAdmission(context.Context, string, hotswap.Source, string, hotswap.CandidateAdmission) (*hotswap.PushResult, error)
}

// HasAdmissionGate reports whether this handler requires admission receipts.
func (h *Handler) HasAdmissionGate() bool { return h != nil && h.resources.AdmissionGate != nil }

func admissionRefusal(err error) error { return fmt.Errorf("%w: %w", hotswap.ErrAdmission, err) }

func (g AdmissionGate) prepare(ctx context.Context, q Request) (hotswap.CandidateAdmission, error) {
	if len(q.Receipt) == 0 {
		return nil, admissionRefusal(errors.New("kernelreceipt/v0 is required"))
	}
	r, err := receipt.Parse(q.Receipt)
	if err != nil {
		return nil, admissionRefusal(fmt.Errorf("parse kernel receipt: %w", err))
	}
	if r.Verdict != receipt.Pass || r.Correctness == nil || r.Correctness.Verdict != receipt.Pass ||
		r.Timing == nil || r.Timing.Verdict != receipt.Pass {
		return nil, admissionRefusal(errors.New("receipt must pass parity and paired timing"))
	}
	for _, name := range []string{receipt.CheckStaticContract, receipt.CheckDeviceParity, receipt.CheckPairedTiming} {
		want, ok := receipt.ExpectedCheckDigest(r, name)
		if !ok || !slices.ContainsFunc(r.Checks, func(check receipt.Check) bool {
			return check.Name == name && check.Verdict == receipt.Pass && check.DefinitionDigest == want
		}) {
			return nil, admissionRefusal(fmt.Errorf("receipt is missing a passing canonical %s check", name))
		}
	}
	if r.Timing.MedianSpeedup <= 1 || r.Timing.CI95[0] <= 1 || r.Timing.CandidateMedianUs >= r.Timing.BaselineMedianUs ||
		r.Timing.OrderRandomization != receipt.OrderInterleavedPCG64 {
		return nil, admissionRefusal(errors.New("receipt does not establish a paired timing improvement"))
	}
	if r.Candidate.SHA256 == r.Baseline.SHA256 {
		return nil, admissionRefusal(errors.New("candidate and baseline CUBIN are identical"))
	}
	if q.Source.Entry == "" || r.Candidate.Kernel != q.Source.Entry {
		return nil, admissionRefusal(errors.New("receipt does not identify the requested kernel entry"))
	}
	if !reflect.DeepEqual(r.Baseline.Launch, r.Candidate.Launch) {
		return nil, admissionRefusal(errors.New("receipt changes the serving launch contract"))
	}
	canonical, err := r.MarshalIndent()
	if err != nil {
		return nil, admissionRefusal(err)
	}
	digest := receipt.DigestBytes(canonical)
	if err := g.Authorize(ctx, digest); err != nil {
		return nil, admissionRefusal(fmt.Errorf("receipt is not authorized: %w", err))
	}
	return func(ctx context.Context, c hotswap.AdmissionCandidate) (string, error) {
		if err := ctx.Err(); err != nil {
			return "", err
		}
		if c.Baseline.CUBINSHA256 != r.Baseline.SHA256 || c.Baseline.Entry != r.Baseline.Kernel {
			return "", errors.New("receipt does not identify the selected baseline")
		}
		if c.Entry != r.Candidate.Kernel || receipt.DigestBytes(c.CUBIN) != r.Candidate.SHA256 {
			return "", errors.New("receipt does not identify the compiled candidate CUBIN")
		}
		launch, err := g.LaunchContract(ctx, c.Baseline)
		if err != nil {
			return "", fmt.Errorf("application launch contract: %w", err)
		}
		if !reflect.DeepEqual(launch, r.Baseline.Launch) {
			return "", errors.New("receipt launch contract differs from the application launch")
		}
		if geometry := c.Geometry; geometry != nil &&
			(launch.Grid.Mode != receipt.GridFixed || launch.Grid.Dims != [3]uint32{geometry.Grid.X, geometry.Grid.Y, geometry.Grid.Z} ||
				launch.Block != [3]uint32{geometry.Block.X, geometry.Block.Y, geometry.Block.Z} || launch.SharedMemBytes != geometry.SharedMem) {
			return "", errors.New("receipt launch contract differs from active geometry")
		}
		sass := ""
		if g.SASS != nil {
			sass = g.SASS(r.Candidate.SHA256)
		}
		check, err := g.Static.CheckStatic(c.CUBIN, sass, c.Entry, r.Candidate.Launch)
		if err != nil {
			return "", fmt.Errorf("kernelcheck: %w", err)
		}
		if !check.Facts.EncodingsVerified || !check.Facts.ContractComplete || !check.Facts.LaunchOK {
			return "", fmt.Errorf("kernelcheck refused candidate: %s", strings.Join(check.Diagnostics, "; "))
		}
		if parity := check.Facts.SASSParity; parity != "equal" && parity != kernelcheck.NoSASSReference {
			return "", fmt.Errorf("kernelcheck SASS parity: %s", parity)
		}
		if n := r.Extensions.NVIDIA; n != nil && check.Target != n.SMTarget {
			return "", fmt.Errorf("kernelcheck target %q differs from receipt %q", check.Target, n.SMTarget)
		}
		return digest, nil
	}, nil
}

// Closed-over transport mutation paths that cannot attach a receipt must not
// bypass the configured gate. Revert selects the application-owned original.
func (h *Handler) guardedEndpoint(endpoint string) error {
	if !h.HasAdmissionGate() {
		return nil
	}
	switch endpoint {
	case "register", "register_graph", "select", "watch", "register_stage", "push_stage", "revert_stage", "set_compile_flags", "set_geometry", "set_check", "set_watch_paths":
		return admissionRefusal(fmt.Errorf("%s is unavailable with receipt admission", endpoint))
	default:
		return nil
	}
}
