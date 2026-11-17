package lineinfo

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"regexp"
	"strings"
)

var regTargetPattern = regexp.MustCompile(`^sm_([0-9]+)([a-z]*)$`)

// RegisterFactStatus describes the evidence state of a per-thread register count.
type RegisterFactStatus string

const (
	RegisterFactUnavailable RegisterFactStatus = "unavailable"
	RegisterFactUnverified  RegisterFactStatus = "unverified"
	RegisterFactAvailable   RegisterFactStatus = "available"
)

// RegisterFact is a per-thread register count and its verification state.
type RegisterFact struct {
	Count  uint32
	Status RegisterFactStatus
	Reason string
}

// RegisterResources holds validated register facts for one compiled entry.
type RegisterResources struct {
	ImageDigest   string
	Entry         string
	Target        string
	DecodedTarget string
	Allocated     RegisterFact
	PeakLive      RegisterFact
	Cap           RegisterFact
	Modeled       RegisterFact
}

// Validate checks identity syntax, numeric target agreement, and fact states.
func (r RegisterResources) Validate() error {
	if digest, err := hex.DecodeString(r.ImageDigest); err != nil || len(digest) != 32 {
		return errors.New("register resources: invalid image digest")
	}
	if r.Entry == "" || strings.TrimSpace(r.Entry) != r.Entry || strings.ContainsRune(r.Entry, 0) {
		return errors.New("register resources: invalid entry")
	}
	if !regTargetPattern.MatchString(r.Target) {
		return errors.New("register resources: invalid target")
	}
	if r.DecodedTarget != "" {
		decoded := strings.TrimPrefix(r.DecodedTarget, "sm_")
		declared := strings.TrimRight(strings.TrimPrefix(r.Target, "sm_"), "abcdefghijklmnopqrstuvwxyz")
		if !strings.HasPrefix(r.DecodedTarget, "sm_") || strings.Trim(decoded, "0123456789") != "" || len(strings.TrimLeft(decoded, "0")) < 2 || strings.TrimLeft(decoded, "0") != strings.TrimLeft(declared, "0") {
			return errors.New("register resources: decoded target is not the declared numeric architecture")
		}
	}
	for _, f := range []struct {
		name string
		fact RegisterFact
	}{{"allocated", r.Allocated}, {"peak live", r.PeakLive}, {"cap", r.Cap}, {"modeled", r.Modeled}} {
		switch f.fact.Status {
		case RegisterFactAvailable:
			if f.fact.Count == 0 && (f.name == "allocated" || f.name == "cap") {
				return fmt.Errorf("register resources: zero %s count", f.name)
			}
		case RegisterFactUnavailable, RegisterFactUnverified:
			if strings.TrimSpace(f.fact.Reason) == "" {
				return fmt.Errorf("register resources: %s has no reason", f.name)
			}
			if f.fact.Status == RegisterFactUnavailable && f.fact.Count != 0 {
				return fmt.Errorf("register resources: unavailable %s has a count", f.name)
			}
		default:
			return fmt.Errorf("register resources: invalid %s status %q", f.name, f.fact.Status)
		}
	}
	return nil
}

// RegisterResources converts the register facts of this selected compiled
// entry into validated [RegisterResources].
func (r *CompiledResources) RegisterResources() (RegisterResources, error) {
	if r == nil || r.SchemaVersion != "compiled-resources/v1" {
		return RegisterResources{}, fmt.Errorf("register resources: compiled-resources/v1 report required")
	}
	for _, digest := range []string{r.SourceDigest, r.ImageDigest} {
		if b, err := hex.DecodeString(digest); err != nil || len(b) != sha256.Size {
			return RegisterResources{}, fmt.Errorf("register resources: invalid producer digest")
		}
	}
	if strings.TrimSpace(r.CompilerVersion) == "" || strings.TrimSpace(r.DisassemblerVersion) == "" {
		return RegisterResources{}, fmt.Errorf("register resources: tool provenance unavailable")
	}
	if len(r.CompilerVersion) > 4096 || len(r.DisassemblerVersion) > 4096 || len(r.CompilerOptions) > 128 {
		return RegisterResources{}, fmt.Errorf("register resources: tool metadata budget exceeded")
	}
	for _, option := range r.CompilerOptions {
		if len(option) > 4096 {
			return RegisterResources{}, fmt.Errorf("register resources: compiler option budget exceeded")
		}
	}
	resources := RegisterResources{ImageDigest: r.ImageDigest, Entry: r.Entry, Target: r.Target, DecodedTarget: r.DecodedTarget}
	for _, f := range []struct {
		name, category string
		fact           ResourceFact
		dst            *RegisterFact
	}{
		{"allocated", "decoded", r.Allocated, &resources.Allocated},
		{"peak live", "derived", r.PeakLive, &resources.PeakLive},
		{"cap", "compiler condition", r.RegisterCap, &resources.Cap},
		{"modeled", "modeled", r.ModelRegisters, &resources.Modeled},
	} {
		reason := f.fact.Reason
		if f.fact.Value == nil {
			if strings.TrimSpace(reason) == "" {
				reason = "not reported"
			}
			*f.dst = RegisterFact{Status: RegisterFactUnavailable, Reason: reason}
			continue
		}
		if *f.fact.Value > uint64(^uint32(0)) {
			return RegisterResources{}, fmt.Errorf("register resources: %s exceeds uint32", f.name)
		}
		if *f.fact.Value == 0 && f.fact.Category == f.category && (f.name == "allocated" || f.name == "cap") {
			return RegisterResources{}, fmt.Errorf("register resources: zero %s", f.name)
		}
		*f.dst = RegisterFact{Count: uint32(*f.fact.Value), Status: RegisterFactUnverified, Reason: reason}
		if f.fact.Category == f.category && reason == "" {
			f.dst.Status = RegisterFactAvailable
		} else if strings.TrimSpace(reason) == "" {
			f.dst.Reason = fmt.Sprintf("category %q, want %q", f.fact.Category, f.category)
		}
	}
	if err := resources.Validate(); err != nil {
		return RegisterResources{}, err
	}
	return resources, nil
}
