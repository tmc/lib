package traysup

import (
	"encoding/json"
	"errors"
	"fmt"
	"strings"
)

// Tier is the fixed capability level of a [Supervisor].
// Tiers are strictly ordered: TierObserve < TierKernel < TierConfig < TierCode.
// Once configured at startup, a supervisor's tier can never be raised via API.
type Tier int

const (
	// TierObserve permits read-only inspection (/status, /logs, /receipts, /provenance).
	TierObserve Tier = iota + 1
	// TierKernel permits observe plus kernel-patch, fixed-profile lifecycle, and allowlisted /pull.
	TierKernel
	// TierConfig permits kernel plus allowlisted profile and flag overrides.
	TierConfig
	// TierCode permits config plus free-form worker argv and environment variables.
	TierCode
)

// ErrTierDenied indicates that an operation requires a higher [Tier] than the
// supervisor's fixed startup tier, or attempted to escalate the tier.
var ErrTierDenied = errors.New("operation denied by supervisor tier")

// ErrDangerousEnv indicates that a request supplied a prohibited environment
// variable below [TierCode].
var ErrDangerousEnv = errors.New("dangerous environment variable rejected")

// ParseTier parses a case-insensitive tier name ("observe", "kernel", "config", "code").
// An empty string returns [TierKernel].
func ParseTier(s string) (Tier, error) {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "", "kernel":
		return TierKernel, nil
	case "observe":
		return TierObserve, nil
	case "config":
		return TierConfig, nil
	case "code":
		return TierCode, nil
	default:
		return 0, fmt.Errorf("unknown tier %q (want observe, kernel, config, or code)", s)
	}
}

// String returns the canonical lowercase name of t.
func (t Tier) String() string {
	switch t {
	case TierObserve:
		return "observe"
	case TierKernel:
		return "kernel"
	case TierConfig:
		return "config"
	case TierCode:
		return "code"
	default:
		return fmt.Sprintf("tier(%d)", int(t))
	}
}

// Valid reports whether t is one of the defined tiers.
func (t Tier) Valid() bool {
	return t >= TierObserve && t <= TierCode
}

// Allows reports whether t is at least required.
func (t Tier) Allows(required Tier) bool {
	return t.Valid() && required.Valid() && t >= required
}

// MarshalText implements [encoding.TextMarshaler].
func (t Tier) MarshalText() ([]byte, error) {
	if !t.Valid() {
		return nil, fmt.Errorf("invalid tier %d", int(t))
	}
	return []byte(t.String()), nil
}

// UnmarshalText implements [encoding.TextUnmarshaler].
func (t *Tier) UnmarshalText(b []byte) error {
	parsed, err := ParseTier(string(b))
	if err != nil {
		return err
	}
	*t = parsed
	return nil
}

// MarshalJSON encodes t as its lowercase string name.
func (t Tier) MarshalJSON() ([]byte, error) {
	if !t.Valid() {
		return nil, fmt.Errorf("invalid tier %d", int(t))
	}
	return json.Marshal(t.String())
}

// UnmarshalJSON decodes a JSON string tier name.
func (t *Tier) UnmarshalJSON(b []byte) error {
	var s string
	if err := json.Unmarshal(b, &s); err != nil {
		return err
	}
	parsed, err := ParseTier(s)
	if err != nil {
		return err
	}
	*t = parsed
	return nil
}

// IsDangerousEnvKey reports whether key is a loader, interpreter, or injection
// environment variable that is hard-denied below [TierCode].
func IsDangerousEnvKey(key string) bool {
	k := strings.ToUpper(strings.TrimSpace(key))
	if k == "" {
		return true
	}
	switch k {
	case "PATH", "GCONV_PATH", "HOSTALIASES", "LOCPATH":
		return true
	}
	if strings.HasPrefix(k, "LD_") ||
		strings.HasPrefix(k, "PYTHON") ||
		strings.HasPrefix(k, "CUDA_INJECTION") ||
		strings.HasSuffix(k, "_PRELOAD") {
		return true
	}
	return false
}

// ValidateEnv checks env keys against the supervisor's tier.
// Below [TierCode], any non-empty env map is rejected (free-form env requires
// [TierCode]), and any dangerous key returns an error wrapping [ErrDangerousEnv].
func ValidateEnv(tier Tier, env map[string]string) error {
	if len(env) == 0 {
		return nil
	}
	for k := range env {
		if strings.TrimSpace(k) == "" || strings.ContainsRune(k, '=') || strings.ContainsRune(k, 0) {
			return fmt.Errorf("invalid env key %q", k)
		}
		if tier < TierCode && IsDangerousEnvKey(k) {
			return fmt.Errorf("%w: %s", ErrDangerousEnv, k)
		}
	}
	if tier < TierCode {
		return fmt.Errorf("%w: free-form env requires tier %s (current %s)", ErrTierDenied, TierCode, tier)
	}
	return nil
}

// ValidateArgv checks free-form worker argv against the supervisor's tier.
// Below [TierCode], free-form argv is rejected. At [TierCode], an empty binary
// name is still rejected.
func ValidateArgv(tier Tier, argv []string) error {
	if len(argv) == 0 {
		return nil
	}
	if tier < TierCode {
		return fmt.Errorf("%w: free-form argv requires tier %s (current %s)", ErrTierDenied, TierCode, tier)
	}
	if strings.TrimSpace(argv[0]) == "" {
		return errors.New("empty worker binary in argv")
	}
	return nil
}
