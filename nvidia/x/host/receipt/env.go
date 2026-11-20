package receipt

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"regexp"
	"slices"
	"strings"
)

// EnvNormV1 names the env_norm_v1 normalization (SLICE1 §20.2).
const EnvNormV1 = "env_norm_v1"

// EnvObserved records the environment variables a run observed but did not
// pin (SLICE1 §20.1): every variable matching one of Prefixes appears in
// exactly one of Values, which holds only allowlisted keys whose values
// match their pattern, or Hashed, which holds the "sha256:" digest of the
// value's [NormalizeEnv] form. It is informational and outside every gate
// digest.
type EnvObserved struct {
	Prefixes []string          `json:"prefixes"`
	Norm     string            `json:"norm"`
	Values   map[string]string `json:"values,omitempty"`
	Hashed   map[string]string `json:"hashed,omitempty"`
}

// envAllowV1 is the env_allow_v1 allowlist (SLICE1 §20.3): key to value
// pattern. A key is never allowlisted by prefix, and a pattern must not be
// able to carry an identifier.
var envAllowV1 = map[string]*regexp.Regexp{
	"NSA_DIRECT_MAX_BLOCKS":          regexp.MustCompile(`^([0-9]+|<default>)$`),
	"NSA_H_GRP_BUDGET_MB":            regexp.MustCompile(`^([0-9]+|<default>)$`),
	"NSA_CHUNK_Q":                    regexp.MustCompile(`^([0-9]+|<default>)$`),
	"CUDA_VISIBLE_DEVICES":           regexp.MustCompile(`^[0-9,]*$`),
	"CUDA_LAUNCH_BLOCKING":           regexp.MustCompile(`^[01]$`),
	"PYTORCH_NO_CUDA_MEMORY_CACHING": regexp.MustCompile(`^[01]$`),
	"CUDA_MODULE_LOADING":            regexp.MustCompile(`^(LAZY|EAGER)$`),
	"CUDA_DEVICE_MAX_CONNECTIONS":    regexp.MustCompile(`^[0-9]+$`),
	"PYTORCH_CUDA_ALLOC_CONF":        regexp.MustCompile(`^[a-z_]+:[A-Za-z0-9.]+(,[a-z_]+:[A-Za-z0-9.]+)*$`),
	"TORCH_CUDA_ARCH_LIST":           regexp.MustCompile(`^[0-9.a+; ]+$`),
	"LLAMA_INFER_FP8_KV":             regexp.MustCompile(`^[01]?$`),
	"LLAMA_INFER_PAGED_KV":           regexp.MustCompile(`^[01]?$`),
	"LLAMA_INFER_LONG_CONTEXT":       regexp.MustCompile(`^[01]?$`),
	"LLAMA_INFER_PAGED_KV_SEQS":      regexp.MustCompile(`^[0-9]+$`),
	"LLAMA_SERVE_GREEN_DECODE_SMS":   regexp.MustCompile(`^[0-9]+$`),
	"LLAMA_SERVE_DTYPE":              regexp.MustCompile(`^(bf16|f16|fp8)$`),
}

// EnvAllowed reports whether key is on the env_allow_v1 allowlist and value
// matches its pattern, so the value may be pinned or recorded as is.
func EnvAllowed(key, value string) bool {
	re, ok := envAllowV1[key]
	return ok && re.MatchString(value)
}

// An Identity is what env_norm_v1 and the residual check remove: the
// producer's home directory (and its real path), username and hostname
// (fully qualified; the short form is its first label).
type Identity struct {
	Home     string
	RealHome string
	User     string
	Host     string
}

func (id Identity) shortHost() string {
	h, _, _ := strings.Cut(id.Host, ".")
	return h
}

var (
	envHomeDirRE = regexp.MustCompile(`/(Users|home)/[^/\s:@]+|/root(/|$)`)
	envURLRE     = regexp.MustCompile(`([A-Za-z][A-Za-z0-9+.-]*)://([^@/\s]*@)?[^:/\s]+(:[0-9]+)?`)
	envSCPRE     = regexp.MustCompile(`[^@\s/:]+@[^:\s/@]+:`)
	envIPv4RE    = regexp.MustCompile(`\b([0-9]{1,3}\.){3}[0-9]{1,3}\b`)
	envIPv6RE    = regexp.MustCompile(`(?i)\[[0-9a-f:.]+\]|\b([0-9a-f]{1,4}:){7}[0-9a-f]{1,4}\b|\b([0-9a-f]{1,4}:){1,6}:([0-9a-f]{1,4}(:[0-9a-f]{1,4})*)?|::[0-9a-f]{1,4}(:[0-9a-f]{1,4})*`)
)

// NormalizeEnv returns the env_norm_v1 form of value v (SLICE1 §20.2):
// home paths become "~", URL userinfo and hosts "<host>", IP literals
// "<ip>", and the username and hostname "<user>" and "<host>". It fails
// closed: if the result still contains the username or hostname, it
// returns an error and no value.
func NormalizeEnv(v string, id Identity) (string, error) {
	// 1. Home directories.
	for _, h := range []string{id.RealHome, id.Home} {
		if h != "" && h != "/" {
			v = strings.ReplaceAll(v, h, "~")
		}
	}
	v = envHomeDirRE.ReplaceAllStringFunc(v, func(m string) string {
		if strings.HasPrefix(m, "/root") {
			return "~" + strings.TrimPrefix(m, "/root")
		}
		return "~"
	})
	// 2. URL authorities and scp-style user@host: prefixes.
	v = envURLRE.ReplaceAllString(v, "$1://<host>")
	v = envSCPRE.ReplaceAllString(v, "<host>:")
	// 3. IP literals.
	v = envIPv4RE.ReplaceAllString(v, "<ip>")
	v = envIPv6RE.ReplaceAllString(v, "<ip>")
	// 4. The username, then the hostname, case-insensitively.
	for _, r := range []struct{ s, with string }{{id.User, "<user>"}, {id.Host, "<host>"}, {id.shortHost(), "<host>"}} {
		if r.s != "" {
			v = regexp.MustCompile(`(?i)`+regexp.QuoteMeta(r.s)).ReplaceAllString(v, r.with)
		}
	}
	// 5. Residual check.
	if err := residual(v, id); err != nil {
		return "", fmt.Errorf("env_norm_v1: %w", err)
	}
	return v, nil
}

// HashEnv returns the "sha256:" digest of v's env_norm_v1 form.
func HashEnv(v string, id Identity) (string, error) {
	n, err := NormalizeEnv(v, id)
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256([]byte(n))
	return "sha256:" + hex.EncodeToString(sum[:]), nil
}

// residual reports whether s contains the username or hostname (either
// form), case-insensitively. Identifiers shorter than 3 characters are not
// checked.
func residual(s string, id Identity) error {
	ls := strings.ToLower(s)
	for _, x := range []struct{ what, s string }{{"username", id.User}, {"hostname", id.Host}, {"hostname", id.shortHost()}} {
		if len(x.s) >= 3 && strings.Contains(ls, strings.ToLower(x.s)) {
			return fmt.Errorf("residual %s remains", x.what)
		}
	}
	return nil
}

// ObserveEnv classifies the variables of environ that match prefixes and
// are not pinned (SLICE1 §20.1, §20.6): an allowlisted key whose value
// matches its pattern is recorded as is, and any other is hashed. It fails
// if a value cannot be normalized.
func ObserveEnv(environ map[string]string, prefixes []string, pinned Env, id Identity) (*EnvObserved, error) {
	o := &EnvObserved{Prefixes: slices.Clone(prefixes), Norm: EnvNormV1}
	for _, k := range sortedKeys(environ) {
		if _, ok := pinned[k]; ok || !slices.ContainsFunc(prefixes, func(p string) bool { return strings.HasPrefix(k, p) }) {
			continue
		}
		v := environ[k]
		if EnvAllowed(k, v) {
			if o.Values == nil {
				o.Values = map[string]string{}
			}
			o.Values[k] = v
			continue
		}
		h, err := HashEnv(v, id)
		if err != nil {
			return nil, fmt.Errorf("observe env %s: %w", k, err)
		}
		if o.Hashed == nil {
			o.Hashed = map[string]string{}
		}
		o.Hashed[k] = h
	}
	return o, nil
}

// validate checks o against the run subject's pinned env (SLICE1 §20.1).
func (o *EnvObserved) validate(field string, pinned Env) error {
	if o.Norm != EnvNormV1 {
		return fmt.Errorf("%s.env_observed.norm %q, want %q", field, o.Norm, EnvNormV1)
	}
	for _, k := range sortedKeys(o.Values) {
		if _, ok := o.Hashed[k]; ok {
			return fmt.Errorf("%s.env_observed: %s is in both values and hashed", field, k)
		}
		if !EnvAllowed(k, o.Values[k]) {
			return fmt.Errorf("%s.env_observed.values.%s is not allowlisted with a matching value; hash it", field, k)
		}
	}
	for _, k := range sortedKeys(o.Hashed) {
		if !ValidDigest(o.Hashed[k]) {
			return fmt.Errorf("%s.env_observed.hashed.%s: invalid digest", field, k)
		}
	}
	for _, k := range append(sortedKeys(o.Values), sortedKeys(o.Hashed)...) {
		if _, ok := pinned[k]; ok {
			return fmt.Errorf("%s.env_observed: %s is also pinned in env", field, k)
		}
	}
	return nil
}

// validatePinned checks that every pinned env key is allowlisted and its
// value matches the key's pattern (SLICE1 §20.1).
func validatePinned(field string, e Env) error {
	for _, k := range sortedKeys(e) {
		if !EnvAllowed(k, e[k]) {
			return fmt.Errorf("%s.env.%s: not on env_allow_v1 or value does not match its pattern", field, k)
		}
	}
	return nil
}

var (
	digestStringRE = regexp.MustCompile(`^sha256:[0-9a-f]{64}$`)
	bareDigestRE   = regexp.MustCompile(`^[0-9a-f]{32,128}$`)
)

// ResidualCheck runs the env_norm_v1 residual check (step 5) over every
// string in v, as JSON encodes it (SLICE1 §20.4): keys and values alike,
// except digest-typed strings ("sha256:<64 hex>", bare hex digests, and
// logprob_bits values), which are skipped, and hex payload fields (hex,
// pattern_hex, bytes_hex), which are decoded and checked as bytes. A
// producer calls it on everything it writes and writes nothing if it
// fails. The error names the JSON path.
func ResidualCheck(v any, id Identity) error {
	data, err := json.Marshal(v)
	if err != nil {
		return fmt.Errorf("residual check: %w", err)
	}
	x, err := decodeValue(data)
	if err != nil {
		return fmt.Errorf("residual check: %w", err)
	}
	return residualWalk("$", "", x, id)
}

func residualWalk(at, key string, x any, id Identity) error {
	switch x := x.(type) {
	case string:
		switch {
		case key == "logprob_bits" || digestStringRE.MatchString(x) || bareDigestRE.MatchString(x):
			return nil
		case key == "hex" || key == "pattern_hex" || key == "bytes_hex":
			b, err := hex.DecodeString(x)
			if err != nil {
				return fmt.Errorf("%s: hex payload: %w", at, err)
			}
			x = string(b)
		}
		if err := residual(x, id); err != nil {
			return fmt.Errorf("%s: %w", at, err)
		}
	case []any:
		for i, e := range x {
			if err := residualWalk(fmt.Sprintf("%s[%d]", at, i), key, e, id); err != nil {
				return err
			}
		}
	case map[string]any:
		for _, k := range sortedKeys(x) {
			if err := residual(k, id); err != nil {
				return fmt.Errorf("%s: a member name: %w", at, err)
			}
			if err := residualWalk(at+"."+k, k, x[k], id); err != nil {
				return err
			}
		}
	}
	return nil
}
