package devloop

import (
	"context"
	"crypto/hmac"
	"crypto/rand"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"mime"
	"net/http"
	"net/url"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"
)

// Tier represents a Layer 4 capability tier fixed at process/runtime creation.
type Tier string

const (
	TierObserve Tier = "observe"
	TierKernel  Tier = "kernel"
	TierConfig  Tier = "config"
	TierCode    Tier = "code"

	// DefaultTier is the default capability tier per Layer 4.
	DefaultTier Tier = TierKernel
)

// Transport represents a Layer 2 listener transport with an associated tier ceiling.
type Transport string

const (
	TransportLoopback Transport = "loopback"
	TransportTailnet  Transport = "tailnet"
	TransportBrowser  Transport = "browser"
)

const (
	// SessionCookieName is the HttpOnly SameSite=Strict HMAC session cookie for /ui/.
	SessionCookieName = "devloop_ui_session"

	// DefaultMaxKernelSourceBytes is the default Layer 5 kernel source size cap (512 KiB).
	DefaultMaxKernelSourceBytes = 512 * 1024

	// DefaultMaxLogBytes is the default Layer 5 compiler/runtime log cap (16 KiB).
	DefaultMaxLogBytes = 16 * 1024

	// DefaultMaxMutationBodyBytes is the default Layer 3 HTTP mutation body size cap (4 MiB).
	DefaultMaxMutationBodyBytes int64 = 4 << 20

	// DefaultContentSecurityPolicy is the strict zero-script, zero-CDN CSP set by HTTPGuard.
	DefaultContentSecurityPolicy = "default-src 'none'; style-src 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
)

var (
	ErrInvalidTier          = errors.New("devloop: invalid capability tier")
	ErrTierRaiseForbidden   = errors.New("devloop: capability tier is fixed at startup and cannot be raised")
	ErrTierInsufficient     = errors.New("devloop: effective tier insufficient for operation")
	ErrInvalidTransport     = errors.New("devloop: invalid transport")
	ErrForbiddenHost        = errors.New("devloop: forbidden Host header")
	ErrUnauthorized         = errors.New("devloop: unauthorized")
	ErrForbiddenOrigin      = errors.New("devloop: forbidden browser Origin or Sec-Fetch-Site")
	ErrUnsupportedMediaType = errors.New("devloop: unsupported media type; application/json required")
	ErrForbiddenEnvKey      = errors.New("devloop: forbidden environment variable key")
	ErrUnknownConfigSetting = errors.New("devloop: unknown configuration setting")
	ErrInvalidConfigValue   = errors.New("devloop: invalid configuration setting value")
	ErrForbiddenPullURL     = errors.New("devloop: pull URL violates allowlist")
	ErrUnsafePath           = errors.New("devloop: unsafe or traversal path")
	ErrInvalidKernelSource  = errors.New("devloop: kernel source violates validation rules")
	ErrForbiddenFlags       = errors.New("devloop: caller-supplied compiler flags are forbidden at kernel tier")
	ErrSignatureMismatch    = errors.New("devloop: CUDA kernel signature lock violation")
)

// DefaultAllowedIncludes is the default bundled header allowlist for NVRTC kernel compilation.
var DefaultAllowedIncludes = []string{
	"cuda_runtime.h",
	"cuda_fp16.h",
	"cuda_bf16.h",
	"cuda_fp8.h",
	"cooperative_groups.h",
	"stdint.h",
	"stddef.h",
	"math.h",
	"float.h",
	"limits.h",
	"cstdint",
	"cstddef",
	"cmath",
	"cfloat",
}

// Valid reports whether t is a known capability tier.
func (t Tier) Valid() bool {
	return t.Rank() > 0
}

// Rank returns the ordering rank of a tier (observe < kernel < config < code), or 0 if invalid.
func (t Tier) Rank() int {
	switch t {
	case TierObserve:
		return 1
	case TierKernel:
		return 2
	case TierConfig:
		return 3
	case TierCode:
		return 4
	default:
		return 0
	}
}

// ParseTier parses a tier string, rejecting unknown values.
func ParseTier(raw string) (Tier, error) {
	t := Tier(strings.ToLower(strings.TrimSpace(raw)))
	if !t.Valid() {
		return "", fmt.Errorf("%w: %q", ErrInvalidTier, raw)
	}
	return t, nil
}

// MinTier returns the lower of two valid tiers. If either is invalid, returns "".
func MinTier(a, b Tier) Tier {
	ra, rb := a.Rank(), b.Rank()
	if ra == 0 || rb == 0 {
		return ""
	}
	if ra <= rb {
		return a
	}
	return b
}

// Valid reports whether tr is a known transport.
func (tr Transport) Valid() bool {
	return tr.Ceiling().Valid()
}

// Ceiling returns the highest capability tier permitted on this transport per Layer 2.
func (tr Transport) Ceiling() Tier {
	switch tr {
	case TransportLoopback:
		return TierCode
	case TransportTailnet:
		return TierKernel
	case TransportBrowser:
		return TierObserve
	default:
		return ""
	}
}

// ParseTransport parses a transport string, rejecting unknown values.
func ParseTransport(raw string) (Transport, error) {
	tr := Transport(strings.ToLower(strings.TrimSpace(raw)))
	if !tr.Valid() {
		return "", fmt.Errorf("%w: %q", ErrInvalidTransport, raw)
	}
	return tr, nil
}

// EffectiveTier computes min(podTier, transport.Ceiling()) per Layer 2.
// If either input is invalid, it fails closed by returning an empty Tier (rank 0).
func EffectiveTier(podTier Tier, transport Transport) Tier {
	return MinTier(podTier, transport.Ceiling())
}

// TierPolicy holds an immutable capability tier fixed at construction.
// There is intentionally no API to raise the tier.
type TierPolicy struct {
	tier Tier
}

// NewTierPolicy constructs a TierPolicy fixed to podTier (defaults to DefaultTier when empty).
func NewTierPolicy(podTier Tier) (*TierPolicy, error) {
	if podTier == "" {
		podTier = DefaultTier
	}
	if !podTier.Valid() {
		return nil, fmt.Errorf("%w: %q", ErrInvalidTier, podTier)
	}
	return &TierPolicy{tier: podTier}, nil
}

// Tier returns the immutable capability tier.
func (p *TierPolicy) Tier() Tier {
	if p == nil {
		return ""
	}
	return p.tier
}

// TryRaiseTier always fails: capability tiers are fixed at startup and cannot
// be raised via any API.
func (p *TierPolicy) TryRaiseTier(target Tier) error {
	if !target.Valid() {
		return fmt.Errorf("%w: %q", ErrInvalidTier, target)
	}
	return fmt.Errorf("%w: fixed at %q, requested %q", ErrTierRaiseForbidden, p.tier, target)
}

// TokenStore manages a 32-byte random bearer token persisted to a 0600 file
// and an HMAC session cookie key derived from that token.
// It never logs or serializes the token.
type TokenStore struct {
	path    string
	token   []byte
	hmacKey []byte
}

// NewTokenStore generates a fresh 32-byte crypto/rand hex token and writes it to path
// with strict 0600 permissions (creating parent directories with 0700 if needed).
// If path is empty, the token is kept in memory only.
func NewTokenStore(path string) (*TokenStore, error) {
	raw := make([]byte, 32)
	if _, err := rand.Read(raw); err != nil {
		return nil, fmt.Errorf("devloop: generate token: %w", err)
	}
	hexToken := hex.EncodeToString(raw)

	if path != "" {
		dir := filepath.Dir(path)
		if err := os.MkdirAll(dir, 0o700); err != nil {
			return nil, fmt.Errorf("devloop: create token dir: %w", err)
		}
		tmp, err := os.CreateTemp(dir, ".tokens-*.tmp")
		if err != nil {
			return nil, fmt.Errorf("devloop: create temp token file: %w", err)
		}
		tmpName := tmp.Name()
		cleanup := true
		defer func() {
			if cleanup {
				_ = os.Remove(tmpName)
			}
		}()
		if err := tmp.Chmod(0o600); err != nil {
			_ = tmp.Close()
			return nil, fmt.Errorf("devloop: chmod token file: %w", err)
		}
		if _, err := tmp.Write([]byte(hexToken + "\n")); err != nil {
			_ = tmp.Close()
			return nil, fmt.Errorf("devloop: write token file: %w", err)
		}
		if err := tmp.Sync(); err != nil {
			_ = tmp.Close()
			return nil, fmt.Errorf("devloop: sync token file: %w", err)
		}
		if err := tmp.Close(); err != nil {
			return nil, fmt.Errorf("devloop: close token file: %w", err)
		}
		if err := os.Rename(tmpName, path); err != nil {
			return nil, fmt.Errorf("devloop: rename token file: %w", err)
		}
		cleanup = false
		if err := os.Chmod(path, 0o600); err != nil {
			return nil, fmt.Errorf("devloop: chmod final token file: %w", err)
		}
	}

	return newTokenStoreFromBytes(path, []byte(hexToken)), nil
}

// LoadTokenStore loads an existing bearer token from a file on disk.
func LoadTokenStore(path string) (*TokenStore, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("devloop: read token file: %w", err)
	}
	trimmed := strings.TrimSpace(string(b))
	if len(trimmed) < 32 {
		return nil, errors.New("devloop: token file contains an invalid or too-short token")
	}
	return newTokenStoreFromBytes(path, []byte(trimmed)), nil
}

func newTokenStoreFromBytes(path string, tok []byte) *TokenStore {
	tokCopy := make([]byte, len(tok))
	copy(tokCopy, tok)
	sum := sha256.Sum256(append([]byte("devloop-session-cookie-v1:"), tokCopy...))
	key := make([]byte, len(sum))
	copy(key, sum[:])
	return &TokenStore{
		path:    path,
		token:   tokCopy,
		hmacKey: key,
	}
}

// Path returns the filesystem path of the token file (empty if in-memory).
func (ts *TokenStore) Path() string {
	if ts == nil {
		return ""
	}
	return ts.path
}

// String prevents accidental logging of token contents.
func (ts *TokenStore) String() string {
	return "TokenStore{redacted}"
}

// GoString prevents accidental %#v logging of token contents.
func (ts *TokenStore) GoString() string {
	return "TokenStore{redacted}"
}

// ValidateToken compares candidate against the stored bearer token in constant time.
func (ts *TokenStore) ValidateToken(candidate string) bool {
	if ts == nil || len(ts.token) == 0 || len(candidate) == 0 {
		return false
	}
	return subtle.ConstantTimeCompare([]byte(candidate), ts.token) == 1
}

// MintSessionCookie creates an HttpOnly, SameSite=Strict HMAC-signed session cookie
// bound to actor and expiring after ttl (defaults to 8 hours if ttl <= 0).
func (ts *TokenStore) MintSessionCookie(actor string, ttl time.Duration) *http.Cookie {
	if ts == nil || len(ts.hmacKey) == 0 {
		return nil
	}
	if strings.TrimSpace(actor) == "" {
		actor = "browser:ui"
	}
	if ttl <= 0 {
		ttl = 8 * time.Hour
	}
	exp := time.Now().UTC().Add(ttl).Unix()
	actorEnc := base64.RawURLEncoding.EncodeToString([]byte(actor))
	payload := actorEnc + "." + strconv.FormatInt(exp, 10)
	sig := ts.signPayload(payload)
	return &http.Cookie{
		Name:     SessionCookieName,
		Value:    payload + "." + sig,
		Path:     "/ui/",
		HttpOnly: true,
		SameSite: http.SameSiteStrictMode,
		MaxAge:   int(ttl.Seconds()),
	}
}

// ValidateSessionCookie validates the HMAC session cookie on r and returns the authenticated actor.
func (ts *TokenStore) ValidateSessionCookie(r *http.Request) (string, bool) {
	if ts == nil || len(ts.hmacKey) == 0 || r == nil {
		return "", false
	}
	c, err := r.Cookie(SessionCookieName)
	if err != nil || c == nil || c.Value == "" {
		return "", false
	}
	parts := strings.Split(c.Value, ".")
	if len(parts) != 3 {
		return "", false
	}
	actorEnc, expStr, sigHex := parts[0], parts[1], parts[2]
	expUnix, err := strconv.ParseInt(expStr, 10, 64)
	if err != nil || time.Now().UTC().Unix() > expUnix {
		return "", false
	}
	expectedSig := ts.signPayload(actorEnc + "." + expStr)
	gotBytes, err1 := hex.DecodeString(sigHex)
	expBytes, err2 := hex.DecodeString(expectedSig)
	if err1 != nil || err2 != nil || !hmac.Equal(gotBytes, expBytes) {
		return "", false
	}
	actorBytes, err := base64.RawURLEncoding.DecodeString(actorEnc)
	if err != nil || len(actorBytes) == 0 {
		return "", false
	}
	return string(actorBytes), true
}

func (ts *TokenStore) signPayload(payload string) string {
	mac := hmac.New(sha256.New, ts.hmacKey)
	_, _ = mac.Write([]byte(payload))
	return hex.EncodeToString(mac.Sum(nil))
}

// Redact replaces the token value inside s with [REDACTED].
func (ts *TokenStore) Redact(s string) string {
	if ts == nil || len(ts.token) == 0 || s == "" {
		return s
	}
	return strings.ReplaceAll(s, string(ts.token), "[REDACTED]")
}

// ExtractBearerToken parses an HTTP Authorization: Bearer <token> header.
func ExtractBearerToken(r *http.Request) (string, bool) {
	if r == nil {
		return "", false
	}
	auth := strings.TrimSpace(r.Header.Get("Authorization"))
	if len(auth) < 7 {
		return "", false
	}
	if !strings.EqualFold(auth[:7], "Bearer ") {
		return "", false
	}
	tok := strings.TrimSpace(auth[7:])
	if tok == "" {
		return "", false
	}
	return tok, true
}

// GuardConfig configures the Layer 2/3/4 HTTP security middleware.
type GuardConfig struct {
	// PodTier is the immutable tier of the runtime (defaults to DefaultTier).
	PodTier Tier
	// Transport is the transport served by this listener (defaults to TransportLoopback).
	Transport Transport
	// Port, when > 0, populates allowed Host headers with 127.0.0.1:<port> and localhost:<port>.
	Port int
	// AllowedHosts explicitly specifies exact allowed Host header values (in addition to Port).
	AllowedHosts []string
	// Tokens validates bearer tokens and HMAC session cookies. Required (nil fails closed).
	Tokens *TokenStore
	// SessionCookiePrefixes lists URL path prefixes where an HttpOnly HMAC session cookie
	// is accepted for safe GET/HEAD reads. Defaults to []string{"/ui/"}.
	SessionCookiePrefixes []string
	// RejectAnyOriginOnMutations forces rejection of any non-empty Origin header on
	// mutations (even same-origin). This behavior is now ON by default unless
	// AllowSameOriginMutations is explicitly set to true (and RejectAnyOriginOnMutations is false).
	// Cross-site Origin and cross-site/same-site Sec-Fetch-Site are ALWAYS rejected on mutations.
	RejectAnyOriginOnMutations bool
	// AllowSameOriginMutations explicitly opts in to permitting same-origin browser
	// mutations on non-/mcp paths when RejectAnyOriginOnMutations is false.
	AllowSameOriginMutations bool
	// MaxMutationBodyBytes caps request body bytes on mutation methods via http.MaxBytesReader.
	// Defaults to DefaultMaxMutationBodyBytes (4 MiB) when <= 0.
	MaxMutationBodyBytes int64
	// ContentSecurityPolicy overrides the strict default CSP header when non-empty.
	ContentSecurityPolicy string
}

// AuthInfo carries verified Layer 2/3/4 authentication and tier metadata in request context.
type AuthInfo struct {
	PodTier       Tier
	Transport     Transport
	EffectiveTier Tier
	Actor         string
	ViaCookie     bool
	BrowserOrigin bool
}

type authCtxKey struct{}

// AuthFromContext retrieves the verified AuthInfo set by HTTPGuard.
func AuthFromContext(ctx context.Context) (AuthInfo, bool) {
	v, ok := ctx.Value(authCtxKey{}).(AuthInfo)
	return v, ok
}

// HTTPGuard enforces Layer 2 (transport ceilings + Origin/Sec-Fetch-Site),
// Layer 3 (exact Host, constant-time bearer token or /ui/ session cookie,
// application/json on mutations), and Layer 4 (effective tier injection) on every endpoint.
func HTTPGuard(cfg GuardConfig) func(http.Handler) http.Handler {
	podTier := cfg.PodTier
	if podTier == "" {
		podTier = DefaultTier
	}
	transport := cfg.Transport
	if transport == "" {
		transport = TransportLoopback
	}
	allowedHosts := make(map[string]struct{})
	allowedOrigins := make(map[string]struct{})
	addHost := func(h string, allowHTTPS bool) {
		h = strings.ToLower(strings.TrimSpace(h))
		if h == "" {
			return
		}
		allowedHosts[h] = struct{}{}
		allowedOrigins["http://"+h] = struct{}{}
		if strings.HasSuffix(h, ":80") {
			allowedOrigins["http://"+strings.TrimSuffix(h, ":80")] = struct{}{}
		}
		if allowHTTPS {
			allowedOrigins["https://"+h] = struct{}{}
			if strings.HasSuffix(h, ":443") {
				allowedOrigins["https://"+strings.TrimSuffix(h, ":443")] = struct{}{}
			}
		}
	}
	if cfg.Port > 0 {
		addHost(fmt.Sprintf("127.0.0.1:%d", cfg.Port), false)
		addHost(fmt.Sprintf("localhost:%d", cfg.Port), false)
	}
	for _, h := range cfg.AllowedHosts {
		addHost(h, transport == TransportTailnet || !isLoopbackHost(h))
	}

	cookiePrefixes := cfg.SessionCookiePrefixes
	if len(cookiePrefixes) == 0 {
		cookiePrefixes = []string{"/ui/"}
	}
	rejectAnyOrigin := cfg.RejectAnyOriginOnMutations || !cfg.AllowSameOriginMutations
	maxBodyBytes := cfg.MaxMutationBodyBytes
	if maxBodyBytes <= 0 {
		maxBodyBytes = DefaultMaxMutationBodyBytes
	}
	csp := strings.TrimSpace(cfg.ContentSecurityPolicy)
	if csp == "" {
		csp = DefaultContentSecurityPolicy
	}

	return func(next http.Handler) http.Handler {
		return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			// Always set strict security response headers on guarded endpoints.
			w.Header().Set("Cache-Control", "no-store")
			w.Header().Set("X-Content-Type-Options", "nosniff")
			w.Header().Set("Content-Security-Policy", csp)

			// 0. Canonicalize and validate URL path before any routing or prefix auth check.
			cleanPath, okPath := validateAndCleanURLPath(r.URL)
			if !okPath {
				writeJSONError(w, http.StatusBadRequest, "invalid or non-canonical request path")
				return
			}

			// 1. Exact Host header check (DNS rebinding guard).
			host := strings.ToLower(strings.TrimSpace(r.Host))
			if _, ok := allowedHosts[host]; !ok {
				writeJSONError(w, http.StatusForbidden, "forbidden host")
				return
			}

			// 2. Authentication on EVERY endpoint (reads included).
			if cfg.Tokens == nil {
				w.Header().Set("WWW-Authenticate", `Bearer realm="devloop"`)
				writeJSONError(w, http.StatusUnauthorized, "unauthorized")
				return
			}

			var (
				authed    bool
				viaCookie bool
				actor     string
			)
			if tok, ok := ExtractBearerToken(r); ok && cfg.Tokens.ValidateToken(tok) {
				authed = true
				actor = strings.TrimSpace(r.Header.Get("X-Devloop-Actor"))
				if actor == "" {
					actor = "bearer"
				}
			} else if isSafeMethod(r.Method) && hasAnyPrefix(cleanPath, cookiePrefixes) {
				if cookieActor, ok := cfg.Tokens.ValidateSessionCookie(r); ok {
					authed = true
					viaCookie = true
					actor = cookieActor
				}
			}

			if !authed {
				w.Header().Set("WWW-Authenticate", `Bearer realm="devloop"`)
				writeJSONError(w, http.StatusUnauthorized, "unauthorized")
				return
			}

			// 3. Origin & Sec-Fetch-Site validation (Layer 2 + MCP Streamable HTTP spec).
			origin := strings.TrimSpace(r.Header.Get("Origin"))
			secFetchSite := strings.ToLower(strings.TrimSpace(r.Header.Get("Sec-Fetch-Site")))
			isMutation := isMutationMethod(r.Method)

			_, sameOrigin := allowedOrigins[strings.ToLower(origin)]
			crossSiteOrigin := origin != "" && !sameOrigin
			crossSiteFetch := secFetchSite != "" && secFetchSite != "none" && secFetchSite != "same-origin"
			isMCPMutation := isMutation && strings.HasPrefix(cleanPath, "/mcp")

			effTransport := transport
			browserOrigin := false
			if crossSiteOrigin || crossSiteFetch {
				browserOrigin = true
				effTransport = TransportBrowser
				if isMutation {
					writeJSONError(w, http.StatusForbidden, "cross-site browser request forbidden on mutation")
					return
				}
			} else if isMutation && origin != "" && (rejectAnyOrigin || isMCPMutation) {
				browserOrigin = true
				effTransport = TransportBrowser
				writeJSONError(w, http.StatusForbidden, "browser Origin header forbidden on mutation")
				return
			} else if origin != "" {
				browserOrigin = true
			}

			// 4. Content-Type: application/json and body size cap required on all mutations.
			if isMutation {
				ct := strings.TrimSpace(r.Header.Get("Content-Type"))
				mediaType, _, err := mime.ParseMediaType(ct)
				if err != nil || !strings.EqualFold(mediaType, "application/json") {
					writeJSONError(w, http.StatusUnsupportedMediaType, "application/json Content-Type required")
					return
				}
				if r.ContentLength > maxBodyBytes {
					writeJSONError(w, http.StatusRequestEntityTooLarge, "request body too large")
					return
				}
				if r.Body != nil {
					r.Body = http.MaxBytesReader(w, r.Body, maxBodyBytes)
				}
			}

			effTier := EffectiveTier(podTier, effTransport)
			if !effTier.Valid() {
				writeJSONError(w, http.StatusForbidden, "invalid capability tier configuration")
				return
			}

			info := AuthInfo{
				PodTier:       podTier,
				Transport:     effTransport,
				EffectiveTier: effTier,
				Actor:         actor,
				ViaCookie:     viaCookie,
				BrowserOrigin: browserOrigin,
			}
			ctx := context.WithValue(r.Context(), authCtxKey{}, info)
			next.ServeHTTP(w, r.WithContext(ctx))
		})
	}
}

// RequireTier returns middleware enforcing that the request's effective tier is at least minTier.
func RequireTier(minTier Tier) func(http.Handler) http.Handler {
	return func(next http.Handler) http.Handler {
		return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if !CheckTier(w, r, minTier) {
				return
			}
			next.ServeHTTP(w, r)
		})
	}
}

// CheckTier verifies that the request carries an AuthInfo with EffectiveTier >= minTier.
// On failure, it writes 403 Forbidden and returns false.
func CheckTier(w http.ResponseWriter, r *http.Request, minTier Tier) bool {
	if !minTier.Valid() {
		writeJSONError(w, http.StatusForbidden, "invalid required tier")
		return false
	}
	info, ok := AuthFromContext(r.Context())
	if !ok || !info.EffectiveTier.Valid() || info.EffectiveTier.Rank() < minTier.Rank() {
		writeJSONError(w, http.StatusForbidden, fmt.Sprintf("tier %q required (effective tier %q)", minTier, info.EffectiveTier))
		return false
	}
	return true
}

func isSafeMethod(method string) bool {
	return method == http.MethodGet || method == http.MethodHead
}

func isMutationMethod(method string) bool {
	switch method {
	case http.MethodPost, http.MethodPut, http.MethodPatch, http.MethodDelete:
		return true
	default:
		return false
	}
}

func hasAnyPrefix(p string, prefixes []string) bool {
	for _, pref := range prefixes {
		if strings.HasPrefix(p, pref) {
			return true
		}
	}
	return false
}

func isLoopbackHost(hostPort string) bool {
	h := strings.ToLower(strings.TrimSpace(hostPort))
	if strings.HasPrefix(h, "[::1]") {
		return true
	}
	if idx := strings.LastIndexByte(h, ':'); idx >= 0 {
		h = h[:idx]
	}
	return h == "localhost" || h == "127.0.0.1" || h == "::1"
}

func validateAndCleanURLPath(u *url.URL) (string, bool) {
	if u == nil {
		return "", false
	}
	p := u.Path
	if p == "" || !strings.HasPrefix(p, "/") {
		return "", false
	}
	if strings.ContainsAny(p, "\\\x00\r\n") {
		return "", false
	}
	trimmed := strings.TrimSuffix(p, "/")
	if trimmed != "" {
		for _, seg := range strings.Split(trimmed[1:], "/") {
			if seg == "" || seg == "." || seg == ".." {
				return "", false
			}
		}
	} else if len(p) > 1 {
		return "", false
	}
	if u.RawPath != "" {
		lowerRaw := strings.ToLower(u.RawPath)
		if strings.Contains(lowerRaw, "%2e") || strings.Contains(lowerRaw, "%2f") || strings.Contains(lowerRaw, "%5c") || strings.Contains(u.RawPath, "..") {
			return "", false
		}
	}
	cleaned := path.Clean(p)
	if strings.HasSuffix(p, "/") && !strings.HasSuffix(cleaned, "/") {
		cleaned += "/"
	}
	if cleaned != p {
		return "", false
	}
	return cleaned, true
}

func writeJSONError(w http.ResponseWriter, status int, msg string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(map[string]string{"error": msg})
}

// ---------------------------------------------------------------------------
// Layer 5: Validation per tier
// ---------------------------------------------------------------------------

var validSlotNameRe = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]*$`)

// ValidateSlotName validates a registered kernel slot filename (strict basename, no traversal).
func ValidateSlotName(slot string) error {
	if slot == "" || strings.ContainsRune(slot, '\x00') {
		return fmt.Errorf("%w: empty or null slot name", ErrUnsafePath)
	}
	if strings.ContainsAny(slot, `/\`) || strings.Contains(slot, "..") || !validSlotNameRe.MatchString(slot) {
		return fmt.Errorf("%w: invalid slot name %q", ErrUnsafePath, slot)
	}
	return nil
}

// ValidateSafeRelPath rejects empty, absolute, backslash, null-byte, newline, or ".." traversal paths.
func ValidateSafeRelPath(p string) error {
	if p == "" || strings.ContainsAny(p, "\x00\r\n") {
		return fmt.Errorf("%w: empty or control-char path", ErrUnsafePath)
	}
	if strings.ContainsRune(p, '\\') || strings.HasPrefix(p, "/") || filepath.IsAbs(p) {
		return fmt.Errorf("%w: absolute or backslash path %q", ErrUnsafePath, p)
	}
	// Reject Windows-style drive letter prefixes like C:foo.
	if len(p) >= 2 && unicode.IsLetter(rune(p[0])) && p[1] == ':' {
		return fmt.Errorf("%w: drive-prefixed path %q", ErrUnsafePath, p)
	}
	for _, seg := range strings.Split(p, "/") {
		if seg == "" || seg == "." || seg == ".." {
			return fmt.Errorf("%w: forbidden path segment in %q", ErrUnsafePath, p)
		}
	}
	cleaned := filepath.Clean(p)
	if cleaned == "." || cleaned == ".." || strings.HasPrefix(cleaned, ".."+string(filepath.Separator)) || filepath.IsAbs(cleaned) {
		return fmt.Errorf("%w: traversal path %q", ErrUnsafePath, p)
	}
	return nil
}

// ValidateCompilerFlags rejects any caller-supplied compiler flags at kernel tier.
// NVRTC uses fixed per-arch options only.
func ValidateCompilerFlags(flags []string) error {
	for _, f := range flags {
		if strings.TrimSpace(f) != "" {
			return fmt.Errorf("%w: %q", ErrForbiddenFlags, f)
		}
	}
	return nil
}

// ValidateKernelSource enforces Layer 5 kernel-tier guards:
// valid slot name, no null bytes, size cap, and strict #include validation
// (no absolute paths, no ".." traversal, only headers in allowedIncludes).
func ValidateKernelSource(slot, source string, allowedIncludes []string, maxBytes int) error {
	if err := ValidateSlotName(slot); err != nil {
		return err
	}
	if maxBytes <= 0 {
		maxBytes = DefaultMaxKernelSourceBytes
	}
	if len(source) == 0 {
		return fmt.Errorf("%w: empty source", ErrInvalidKernelSource)
	}
	if len(source) > maxBytes {
		return fmt.Errorf("%w: source size %d exceeds max %d bytes", ErrInvalidKernelSource, len(source), maxBytes)
	}
	if strings.ContainsRune(source, '\x00') {
		return fmt.Errorf("%w: source contains null byte", ErrInvalidKernelSource)
	}

	allowed := make(map[string]struct{}, len(allowedIncludes))
	for _, inc := range allowedIncludes {
		inc = strings.TrimSpace(inc)
		inc = strings.Trim(inc, `"<>`)
		if inc != "" {
			allowed[inc] = struct{}{}
		}
	}

	// Perform C/C++ translation phase 2 (splice backslash line continuations) BEFORE
	// phase 3 (comment stripping) and preprocessor directive scanning so split directives
	// like `#inc\` + `\nlude` or `#\` + `\r\ninclude` cannot evade validation.
	stripped := stripCComments(spliceLineContinuations(source))
	lines := strings.Split(stripped, "\n")
	for i, line := range lines {
		rest, isDir := stripDirectiveHash(line)
		if !isDir {
			continue
		}
		dirName, afterDir := splitLeadingIdent(rest)
		switch dirName {
		case "include_next":
			return fmt.Errorf("%w: line %d: #include_next is forbidden", ErrInvalidKernelSource, i+1)
		case "import":
			return fmt.Errorf("%w: line %d: #import is forbidden", ErrInvalidKernelSource, i+1)
		case "embed":
			return fmt.Errorf("%w: line %d: #embed is forbidden", ErrInvalidKernelSource, i+1)
		case "include":
			// validated below
		default:
			continue
		}
		target := strings.TrimSpace(afterDir)
		if len(target) < 3 {
			return fmt.Errorf("%w: line %d: malformed #include", ErrInvalidKernelSource, i+1)
		}
		var header, trailing string
		switch target[0] {
		case '"':
			end := strings.IndexByte(target[1:], '"')
			if end < 0 {
				return fmt.Errorf("%w: line %d: unterminated #include", ErrInvalidKernelSource, i+1)
			}
			header = target[1 : 1+end]
			trailing = strings.TrimSpace(target[2+end:])
		case '<':
			end := strings.IndexByte(target[1:], '>')
			if end < 0 {
				return fmt.Errorf("%w: line %d: unterminated #include", ErrInvalidKernelSource, i+1)
			}
			header = target[1 : 1+end]
			trailing = strings.TrimSpace(target[2+end:])
		default:
			return fmt.Errorf("%w: line %d: macro or computed #include is forbidden", ErrInvalidKernelSource, i+1)
		}
		if trailing != "" {
			return fmt.Errorf("%w: line %d: unexpected trailing tokens after #include", ErrInvalidKernelSource, i+1)
		}

		if err := ValidateSafeRelPath(header); err != nil {
			return fmt.Errorf("%w: line %d: forbidden #include %q (%v)", ErrInvalidKernelSource, i+1, header, err)
		}
		if _, ok := allowed[header]; !ok {
			return fmt.Errorf("%w: line %d: header %q not in allowlist", ErrInvalidKernelSource, i+1, header)
		}
	}
	return nil
}

// SettingSpec describes a schema entry for Layer 4/5 config-tier settings.
type SettingSpec struct {
	Type string   // "string", "int", "float", "bool", "enum"
	Enum []string // allowed values for "enum"
	Min  *float64 // optional numeric minimum
	Max  *float64 // optional numeric maximum
}

// ConfigSchema maps allowed configuration setting keys to their SettingSpec.
type ConfigSchema map[string]SettingSpec

// DefaultConfigSchema returns the default schema for config-tier settings.
func DefaultConfigSchema() ConfigSchema {
	return ConfigSchema{
		"cuda_compat": {
			Type: "enum",
			Enum: []string{"base", "13.4", "13.5"},
		},
		"launch_profile": {
			Type: "string",
		},
		"enable_cuda_graph": {
			Type: "bool",
		},
	}
}

var validEnvKeyRe = regexp.MustCompile(`^[A-Za-z_][A-Za-z0-9_]*$`)

// ValidateEnvKey enforces the Layer 5 hard denylist covering code-loading and linker/runtime
// environment variables (LD_*, PYTHON*, PATH, CUDA_INJECTION*, *_PRELOAD, DYLD_*, etc.).
func ValidateEnvKey(key string) error {
	if key == "" || !validEnvKeyRe.MatchString(key) {
		return fmt.Errorf("%w: invalid env key %q", ErrForbiddenEnvKey, key)
	}
	upper := strings.ToUpper(key)
	switch upper {
	case "PATH", "ENV", "BASH_ENV", "IFS", "NODE_OPTIONS", "JAVA_TOOL_OPTIONS", "PERL5OPT", "RUBYOPT", "GCONV_PATH":
		return fmt.Errorf("%w: %q is on the hard denylist", ErrForbiddenEnvKey, key)
	}
	deniedPrefixes := []string{
		"LD_",
		"DYLD_",
		"PYTHON",
		"CUDA_INJECTION",
		"CUPTI_INJECTION",
		"NVTX_INJECTION",
	}
	for _, pref := range deniedPrefixes {
		if strings.HasPrefix(upper, pref) {
			return fmt.Errorf("%w: %q matches forbidden prefix %q", ErrForbiddenEnvKey, key, pref)
		}
	}
	if strings.HasSuffix(upper, "_PRELOAD") {
		return fmt.Errorf("%w: %q matches forbidden suffix _PRELOAD", ErrForbiddenEnvKey, key)
	}
	return nil
}

// ValidateConfigSetting checks key against the env denylist and schema, then validates val.
func ValidateConfigSetting(key string, val any, schema ConfigSchema) error {
	if err := ValidateEnvKey(key); err != nil {
		return err
	}
	spec, ok := schema[key]
	if !ok {
		return fmt.Errorf("%w: %q", ErrUnknownConfigSetting, key)
	}
	switch spec.Type {
	case "enum":
		s, ok := val.(string)
		if !ok {
			return fmt.Errorf("%w: %q expects string enum", ErrInvalidConfigValue, key)
		}
		for _, allowed := range spec.Enum {
			if s == allowed {
				return nil
			}
		}
		return fmt.Errorf("%w: %q value %q not in %v", ErrInvalidConfigValue, key, s, spec.Enum)
	case "string":
		s, ok := val.(string)
		if !ok || strings.ContainsRune(s, '\x00') {
			return fmt.Errorf("%w: %q expects valid string", ErrInvalidConfigValue, key)
		}
		return nil
	case "bool":
		if _, ok := val.(bool); !ok {
			return fmt.Errorf("%w: %q expects bool", ErrInvalidConfigValue, key)
		}
		return nil
	case "int":
		var n float64
		switch v := val.(type) {
		case int:
			n = float64(v)
		case int64:
			n = float64(v)
		case float64:
			if v != float64(int64(v)) {
				return fmt.Errorf("%w: %q expects integer", ErrInvalidConfigValue, key)
			}
			n = v
		default:
			return fmt.Errorf("%w: %q expects integer", ErrInvalidConfigValue, key)
		}
		if spec.Min != nil && n < *spec.Min {
			return fmt.Errorf("%w: %q value %v < min %v", ErrInvalidConfigValue, key, n, *spec.Min)
		}
		if spec.Max != nil && n > *spec.Max {
			return fmt.Errorf("%w: %q value %v > max %v", ErrInvalidConfigValue, key, n, *spec.Max)
		}
		return nil
	case "float":
		var n float64
		switch v := val.(type) {
		case float64:
			n = v
		case float32:
			n = float64(v)
		case int:
			n = float64(v)
		case int64:
			n = float64(v)
		default:
			return fmt.Errorf("%w: %q expects float", ErrInvalidConfigValue, key)
		}
		if spec.Min != nil && n < *spec.Min {
			return fmt.Errorf("%w: %q value %v < min %v", ErrInvalidConfigValue, key, n, *spec.Min)
		}
		if spec.Max != nil && n > *spec.Max {
			return fmt.Errorf("%w: %q value %v > max %v", ErrInvalidConfigValue, key, n, *spec.Max)
		}
		return nil
	default:
		return fmt.Errorf("%w: unsupported schema type %q for %q", ErrInvalidConfigValue, spec.Type, key)
	}
}

// PullAllowlist defines Layer 5 pull validation constraints.
type PullAllowlist struct {
	Schemes  []string // e.g. ["https", "s3", "oci"]; "http" and "file" are always rejected
	Hosts    []string // exact allowed hostnames (for https/oci)
	Buckets  []string // exact allowed bucket names (for s3/gs)
	Prefixes []string // allowed path prefixes (e.g. "/models/", "checkpoints/")
	MaxBytes int64    // optional size cap
}

// ValidatePullURL validates rawURL against Layer 5 pull rules:
// rejects http://, file://, off-allowlist scheme/host/bucket/prefix, userinfo, and path traversal.
func ValidatePullURL(rawURL string, allowlist PullAllowlist) error {
	if rawURL == "" || strings.ContainsRune(rawURL, '\x00') {
		return fmt.Errorf("%w: empty or null URL", ErrForbiddenPullURL)
	}
	u, err := url.Parse(rawURL)
	if err != nil {
		return fmt.Errorf("%w: parse error: %v", ErrForbiddenPullURL, err)
	}
	scheme := strings.ToLower(u.Scheme)
	// Hard deny http and file regardless of allowlist configuration.
	if scheme == "" || scheme == "http" || scheme == "file" || scheme == "ftp" || scheme == "data" || scheme == "javascript" {
		return fmt.Errorf("%w: scheme %q is forbidden", ErrForbiddenPullURL, scheme)
	}
	schemes := allowlist.Schemes
	if len(schemes) == 0 {
		schemes = []string{"https", "s3", "oci"}
	}
	if !containsFold(schemes, scheme) {
		return fmt.Errorf("%w: scheme %q not in allowlist", ErrForbiddenPullURL, scheme)
	}
	if u.User != nil {
		return fmt.Errorf("%w: embedded URL credentials are forbidden", ErrForbiddenPullURL)
	}

	host := strings.ToLower(u.Hostname())
	if host == "" {
		return fmt.Errorf("%w: missing host or bucket", ErrForbiddenPullURL)
	}

	if scheme == "s3" || scheme == "gs" {
		if !containsFold(allowlist.Buckets, host) && !containsFold(allowlist.Hosts, host) {
			return fmt.Errorf("%w: bucket %q not in allowlist", ErrForbiddenPullURL, host)
		}
	} else {
		if !containsFold(allowlist.Hosts, host) {
			return fmt.Errorf("%w: host %q not in allowlist", ErrForbiddenPullURL, host)
		}
	}

	// Reject any traversal segment in raw or decoded path.
	rawPath := u.EscapedPath()
	if strings.Contains(rawPath, "..") || strings.Contains(u.Path, "..") || strings.ContainsRune(u.Path, '\\') {
		return fmt.Errorf("%w: path traversal in URL %q", ErrForbiddenPullURL, rawURL)
	}
	rel := strings.TrimPrefix(u.Path, "/")
	if rel != "" {
		if err := ValidateSafeRelPath(rel); err != nil {
			return fmt.Errorf("%w: %v", ErrForbiddenPullURL, err)
		}
	}

	if len(allowlist.Prefixes) > 0 {
		matched := false
		for _, pref := range allowlist.Prefixes {
			normPref := strings.TrimPrefix(pref, "/")
			if strings.HasPrefix(rel, normPref) {
				matched = true
				break
			}
		}
		if !matched {
			return fmt.Errorf("%w: path %q outside allowed prefixes", ErrForbiddenPullURL, u.Path)
		}
	}

	return nil
}

func containsFold(list []string, target string) bool {
	for _, s := range list {
		if strings.EqualFold(strings.TrimSpace(s), target) {
			return true
		}
	}
	return false
}

// ---------------------------------------------------------------------------
// CUDA Kernel Signature Lock
// ---------------------------------------------------------------------------

// KernelParam represents a single parameter of a CUDA kernel declaration.
type KernelParam struct {
	Raw            string `json:"raw"`
	NormalizedType string `json:"normalized_type"`
	Name           string `json:"name,omitempty"`
}

// KernelSignature represents a parsed __global__ or __tile_global__ CUDA kernel signature.
type KernelSignature struct {
	Qualifier      string        `json:"qualifier"`
	ExternC        bool          `json:"extern_c,omitempty"`
	TemplateParams string        `json:"template_params,omitempty"`
	ReturnType     string        `json:"return_type"`
	Name           string        `json:"name"`
	Params         []KernelParam `json:"params"`
	Canonical      string        `json:"canonical"`
}

// ExtractCUDASignatures parses all __global__ and __tile_global__ kernel declarations in source,
// supporting extern "C", template<...>, __launch_bounds__(...), and multi-line parameter lists.
// Preprocessor #define macro bodies (including backslash continuations) are skipped so macro
// templates defining __global__ void NAME(...) are not misparsed as conflicting declarations.
func ExtractCUDASignatures(source string) ([]KernelSignature, error) {
	clean := stripPreprocessorDefines(stripCComments(spliceLineContinuations(source)))
	var sigs []KernelSignature
	seen := make(map[string]KernelSignature)

	// Track extern "C" { ... } brace depth.
	n := len(clean)
	braceDepth := 0
	externCBraceDepths := make(map[int]bool)

	for i := 0; i < n; {
		ch := clean[i]
		if ch == '{' {
			braceDepth++
			i++
			continue
		}
		if ch == '}' {
			delete(externCBraceDepths, braceDepth)
			if braceDepth > 0 {
				braceDepth--
			}
			i++
			continue
		}

		// Detect extern "C" { ... } block opening.
		if matchWordAt(clean, i, "extern") {
			j := skipSpaces(clean, i+len("extern"))
			if j < n && strings.HasPrefix(clean[j:], `"C"`) {
				k := skipSpaces(clean, j+3)
				if k < n && clean[k] == '{' {
					braceDepth++
					externCBraceDepths[braceDepth] = true
					i = k + 1
					continue
				}
			}
		}

		var qual string
		if matchWordAt(clean, i, "__global__") {
			qual = "__global__"
		} else if matchWordAt(clean, i, "__tile_global__") {
			qual = "__tile_global__"
		} else {
			i++
			continue
		}

		// Look backwards (up to last ';', '{', '}') for inline extern "C" or template<...>.
		prefixStart := i
		for prefixStart > 0 {
			c := clean[prefixStart-1]
			if c == ';' || c == '{' || c == '}' {
				break
			}
			prefixStart--
		}
		prefix := strings.TrimSpace(clean[prefixStart:i])
		externC := len(externCBraceDepths) > 0 || strings.Contains(prefix, `extern "C"`) || strings.Contains(prefix, `extern"C"`)
		tmplParams := extractTemplateClause(prefix)

		// Scan forward past qualifier to find return type, kernel name, and parameter list (...).
		pos := i + len(qual)
		sig, nextPos, err := parseKernelAfterQualifier(clean, pos, qual, externC, tmplParams)
		if err != nil {
			return nil, err
		}
		if prev, exists := seen[sig.Name]; exists {
			if prev.Canonical != sig.Canonical {
				return nil, fmt.Errorf("%w: conflicting declarations for kernel %q: %q vs %q", ErrSignatureMismatch, sig.Name, prev.Canonical, sig.Canonical)
			}
		} else {
			seen[sig.Name] = sig
			sigs = append(sigs, sig)
		}
		i = nextPos
	}

	return sigs, nil
}

// VerifySignatureLock ensures candidateSource preserves the exact set of CUDA kernel
// entry points, qualifiers, template signatures, parameter counts, and normalized parameter types
// from baselineSource.
func VerifySignatureLock(baselineSource, candidateSource string) error {
	baseSigs, err := ExtractCUDASignatures(baselineSource)
	if err != nil {
		return fmt.Errorf("%w: parse baseline: %v", ErrSignatureMismatch, err)
	}
	candSigs, err := ExtractCUDASignatures(candidateSource)
	if err != nil {
		return fmt.Errorf("%w: parse candidate: %v", ErrSignatureMismatch, err)
	}

	baseMap := make(map[string]KernelSignature, len(baseSigs))
	for _, s := range baseSigs {
		baseMap[s.Name] = s
	}
	candMap := make(map[string]KernelSignature, len(candSigs))
	for _, s := range candSigs {
		candMap[s.Name] = s
	}

	for name, b := range baseMap {
		c, ok := candMap[name]
		if !ok {
			return fmt.Errorf("%w: missing baseline kernel %q", ErrSignatureMismatch, name)
		}
		if b.ExternC != c.ExternC {
			return fmt.Errorf("%w: kernel %q extern \"C\" linkage changed (%v -> %v)", ErrSignatureMismatch, name, b.ExternC, c.ExternC)
		}
		if b.Qualifier != c.Qualifier {
			return fmt.Errorf("%w: kernel %q qualifier changed (%s -> %s)", ErrSignatureMismatch, name, b.Qualifier, c.Qualifier)
		}
		if b.TemplateParams != c.TemplateParams {
			return fmt.Errorf("%w: kernel %q template params changed (%q -> %q)", ErrSignatureMismatch, name, b.TemplateParams, c.TemplateParams)
		}
		if b.ReturnType != c.ReturnType {
			return fmt.Errorf("%w: kernel %q return type changed (%q -> %q)", ErrSignatureMismatch, name, b.ReturnType, c.ReturnType)
		}
		if len(b.Params) != len(c.Params) {
			return fmt.Errorf("%w: kernel %q param count changed (%d -> %d)", ErrSignatureMismatch, name, len(b.Params), len(c.Params))
		}
		for idx := range b.Params {
			if b.Params[idx].NormalizedType != c.Params[idx].NormalizedType {
				return fmt.Errorf("%w: kernel %q param %d type changed (%q -> %q)",
					ErrSignatureMismatch, name, idx, b.Params[idx].NormalizedType, c.Params[idx].NormalizedType)
			}
		}
	}

	for name := range candMap {
		if _, ok := baseMap[name]; !ok {
			return fmt.Errorf("%w: unexpected new kernel entry %q", ErrSignatureMismatch, name)
		}
	}

	if err := verifyPreprocessorSignatureLock(baselineSource, candidateSource, baseSigs); err != nil {
		return err
	}

	return nil
}

func parseKernelAfterQualifier(src string, pos int, qual string, externC bool, tmplParams string) (KernelSignature, int, error) {
	n := len(src)
	var headerTokens []string
	paramStart := -1

	for pos < n {
		pos = skipSpaces(src, pos)
		if pos >= n {
			break
		}
		if src[pos] == '(' {
			if len(headerTokens) > 0 && isAttrWithArgs(headerTokens[len(headerTokens)-1]) {
				headerTokens = headerTokens[:len(headerTokens)-1]
				endParen := findMatchingDelimiter(src, pos, '(', ')')
				if endParen < 0 {
					return KernelSignature{}, n, fmt.Errorf("%w: unterminated attribute parens", ErrSignatureMismatch)
				}
				pos = endParen + 1
				continue
			}
			paramStart = pos
			break
		}
		if src[pos] == ';' || src[pos] == '{' {
			return KernelSignature{}, pos + 1, fmt.Errorf("%w: malformed kernel declaration after %s", ErrSignatureMismatch, qual)
		}
		if src[pos] == '"' {
			end := pos + 1
			for end < n && src[end] != '"' {
				if src[end] == '\\' && end+1 < n {
					end += 2
					continue
				}
				end++
			}
			if end < n {
				end++
			}
			if len(headerTokens) > 0 && headerTokens[len(headerTokens)-1] == "extern" && src[pos:end] == `"C"` {
				externC = true
				headerTokens = headerTokens[:len(headerTokens)-1]
			}
			pos = end
			continue
		}
		if src[pos] == '<' {
			end := findMatchingDelimiter(src, pos, '<', '>')
			if end < 0 {
				return KernelSignature{}, n, fmt.Errorf("%w: unterminated template args", ErrSignatureMismatch)
			}
			headerTokens = append(headerTokens, src[pos:end+1])
			pos = end + 1
			continue
		}
		if isIdentStart(src[pos]) {
			end := pos + 1
			for end < n && isIdentCont(src[end]) {
				end++
			}
			tok := src[pos:end]
			switch tok {
			case "__forceinline__", "__noinline__", "static", "inline", "constexpr", "__device__", "__host__":
				// ignore linkage/inline hints
			default:
				headerTokens = append(headerTokens, tok)
			}
			pos = end
			continue
		}
		if pos+1 < n && src[pos:pos+2] == "::" {
			headerTokens = append(headerTokens, "::")
			pos += 2
			continue
		}
		headerTokens = append(headerTokens, src[pos:pos+1])
		pos++
	}

	if paramStart < 0 || len(headerTokens) < 2 {
		return KernelSignature{}, pos, fmt.Errorf("%w: could not parse kernel name and return type", ErrSignatureMismatch)
	}

	paramEnd := findMatchingDelimiter(src, paramStart, '(', ')')
	if paramEnd < 0 {
		return KernelSignature{}, n, fmt.Errorf("%w: unterminated parameter list", ErrSignatureMismatch)
	}

	kernelName := headerTokens[len(headerTokens)-1]
	retType := normalizeTypeTokens(headerTokens[:len(headerTokens)-1])

	rawParamList := strings.TrimSpace(src[paramStart+1 : paramEnd])
	params, err := parseParamList(rawParamList)
	if err != nil {
		return KernelSignature{}, paramEnd + 1, err
	}

	paramTypes := make([]string, len(params))
	for idx, p := range params {
		paramTypes[idx] = p.NormalizedType
	}
	var canonical strings.Builder
	if tmplParams != "" {
		canonical.WriteString("template<")
		canonical.WriteString(tmplParams)
		canonical.WriteString("> ")
	}
	if externC {
		canonical.WriteString(`extern "C" `)
	}
	canonical.WriteString(qual)
	canonical.WriteByte(' ')
	canonical.WriteString(retType)
	canonical.WriteByte(' ')
	canonical.WriteString(kernelName)
	canonical.WriteByte('(')
	canonical.WriteString(strings.Join(paramTypes, ", "))
	canonical.WriteByte(')')

	return KernelSignature{
		Qualifier:      qual,
		ExternC:        externC,
		TemplateParams: tmplParams,
		ReturnType:     retType,
		Name:           kernelName,
		Params:         params,
		Canonical:      canonical.String(),
	}, paramEnd + 1, nil
}

func isAttrWithArgs(tok string) bool {
	switch tok {
	case "__launch_bounds__", "__attribute__", "__declspec", "__cluster_dims__", "alignas":
		return true
	default:
		return false
	}
}

func extractTemplateClause(prefix string) string {
	idx := strings.LastIndex(prefix, "template")
	if idx < 0 {
		return ""
	}
	after := skipSpaces(prefix, idx+len("template"))
	if after >= len(prefix) || prefix[after] != '<' {
		return ""
	}
	end := findMatchingDelimiter(prefix, after, '<', '>')
	if end < 0 {
		return ""
	}
	inner := prefix[after+1 : end]
	parts := splitTopLevel(inner, ',')
	normParts := make([]string, 0, len(parts))
	for _, p := range parts {
		p = strings.TrimSpace(p)
		if p == "" {
			continue
		}
		if eq := strings.IndexByte(p, '='); eq >= 0 {
			p = strings.TrimSpace(p[:eq])
		}
		toks := tokenizeTypeExpr(p)
		if len(toks) >= 2 && isIdentWord(toks[len(toks)-1]) && !isCTypeKeyword(toks[len(toks)-1]) {
			toks = toks[:len(toks)-1]
		}
		norm := normalizeTypeTokens(toks)
		if norm == "class" {
			norm = "typename"
		}
		normParts = append(normParts, norm)
	}
	return strings.Join(normParts, ", ")
}

func parseParamList(raw string) ([]KernelParam, error) {
	raw = strings.TrimSpace(raw)
	if raw == "" || raw == "void" {
		return nil, nil
	}
	parts := splitTopLevel(raw, ',')
	params := make([]KernelParam, 0, len(parts))
	for _, part := range parts {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		noDefault := stripTopLevelDefault(part)
		toks := tokenizeTypeExpr(noDefault)
		if len(toks) == 0 {
			continue
		}

		filtered := make([]string, 0, len(toks))
		for _, tok := range toks {
			switch tok {
			case "__restrict__", "__restrict", "restrict":
				continue
			default:
				filtered = append(filtered, tok)
			}
		}

		var arraySuffix []string
		for len(filtered) > 0 && strings.HasPrefix(filtered[len(filtered)-1], "[") {
			arraySuffix = append([]string{filtered[len(filtered)-1]}, arraySuffix...)
			filtered = filtered[:len(filtered)-1]
		}

		var name string
		if len(filtered) >= 2 {
			last := filtered[len(filtered)-1]
			if isIdentWord(last) && !isCTypeKeyword(last) && !allQualifiers(filtered[:len(filtered)-1]) {
				name = last
				filtered = filtered[:len(filtered)-1]
			}
		}

		normType := normalizeTypeTokens(filtered)
		for _, arr := range arraySuffix {
			normType += arr
		}
		params = append(params, KernelParam{
			Raw:            part,
			NormalizedType: normType,
			Name:           name,
		})
	}
	return params, nil
}

func stripTopLevelDefault(s string) string {
	depth := 0
	for i := 0; i < len(s); i++ {
		switch s[i] {
		case '<', '(', '[':
			depth++
		case '>', ')', ']':
			if depth > 0 {
				depth--
			}
		case '=':
			if depth == 0 {
				return strings.TrimSpace(s[:i])
			}
		}
	}
	return s
}

func tokenizeTypeExpr(s string) []string {
	var toks []string
	n := len(s)
	for i := 0; i < n; {
		if unicode.IsSpace(rune(s[i])) {
			i++
			continue
		}
		if s[i] == '<' {
			end := findMatchingDelimiter(s, i, '<', '>')
			if end < 0 {
				toks = append(toks, s[i:])
				break
			}
			inner := s[i+1 : end]
			subParts := splitTopLevel(inner, ',')
			for idx, sp := range subParts {
				subParts[idx] = normalizeTypeTokens(tokenizeTypeExpr(sp))
			}
			toks = append(toks, "<"+strings.Join(subParts, ", ")+">")
			i = end + 1
			continue
		}
		if s[i] == '[' {
			end := findMatchingDelimiter(s, i, '[', ']')
			if end < 0 {
				toks = append(toks, s[i:])
				break
			}
			toks = append(toks, "["+strings.TrimSpace(s[i+1:end])+"]")
			i = end + 1
			continue
		}
		if i+1 < n && s[i:i+2] == "::" {
			toks = append(toks, "::")
			i += 2
			continue
		}
		if isIdentStart(s[i]) {
			j := i + 1
			for j < n && isIdentCont(s[j]) {
				j++
			}
			toks = append(toks, s[i:j])
			i = j
			continue
		}
		toks = append(toks, s[i:i+1])
		i++
	}
	return toks
}

func normalizeTypeTokens(toks []string) string {
	if len(toks) == 0 {
		return ""
	}
	// Normalize East-const `T const *` -> `const T *` when `const` appears immediately before `*` or `&`
	// and after a base type token (e.g. `float const*` -> `const float*`).
	out := make([]string, len(toks))
	copy(out, toks)
	if len(out) >= 2 && out[0] != "const" {
		for i := 1; i < len(out); i++ {
			if out[i] == "const" && (i+1 < len(out) && (out[i+1] == "*" || out[i+1] == "&")) {
				hasPtrBefore := false
				for j := 0; j < i; j++ {
					if out[j] == "*" || out[j] == "&" {
						hasPtrBefore = true
						break
					}
				}
				if !hasPtrBefore {
					reordered := make([]string, 0, len(out))
					reordered = append(reordered, "const")
					reordered = append(reordered, out[:i]...)
					reordered = append(reordered, out[i+1:]...)
					out = reordered
					break
				}
			}
		}
	}

	var b strings.Builder
	for i, tok := range out {
		if i > 0 {
			prev := out[i-1]
			needSpace := true
			if tok == "*" || tok == "&" || tok == "::" || prev == "::" || strings.HasPrefix(tok, "<") || strings.HasPrefix(tok, "[") {
				needSpace = false
			}
			if (prev == "*" || prev == "&") && (tok == "*" || tok == "&") {
				needSpace = false
			}
			if needSpace {
				b.WriteByte(' ')
			}
		}
		b.WriteString(tok)
	}
	return b.String()
}

func allQualifiers(toks []string) bool {
	if len(toks) == 0 {
		return true
	}
	for _, t := range toks {
		switch t {
		case "const", "volatile", "struct", "class", "enum", "typename", "signed", "unsigned", "long", "short":
			continue
		default:
			return false
		}
	}
	return true
}

func isCTypeKeyword(tok string) bool {
	switch tok {
	case "void", "bool", "char", "short", "int", "long", "float", "double",
		"signed", "unsigned", "const", "volatile", "struct", "class", "enum", "typename",
		"half", "half2", "__half", "__half2", "__nv_bfloat16", "__nv_bfloat162",
		"__nv_fp8_e4m3", "__nv_fp8_e5m2", "__nv_fp8x2_e4m3", "__nv_fp8x4_e4m3",
		"int8_t", "int16_t", "int32_t", "int64_t",
		"uint8_t", "uint16_t", "uint32_t", "uint64_t",
		"size_t", "ptrdiff_t", "dim3",
		"float2", "float4", "int2", "int4", "uint2", "uint4", "bfloat16":
		return true
	default:
		return false
	}
}

func isIdentStart(c byte) bool {
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'
}

func isIdentCont(c byte) bool {
	return isIdentStart(c) || (c >= '0' && c <= '9')
}

func isIdentWord(s string) bool {
	if len(s) == 0 || !isIdentStart(s[0]) {
		return false
	}
	for i := 1; i < len(s); i++ {
		if !isIdentCont(s[i]) {
			return false
		}
	}
	return true
}

func matchWordAt(s string, pos int, word string) bool {
	if pos+len(word) > len(s) || s[pos:pos+len(word)] != word {
		return false
	}
	if pos > 0 && isIdentCont(s[pos-1]) {
		return false
	}
	end := pos + len(word)
	if end < len(s) && isIdentCont(s[end]) {
		return false
	}
	return true
}

func skipSpaces(s string, pos int) int {
	for pos < len(s) && unicode.IsSpace(rune(s[pos])) {
		pos++
	}
	return pos
}

func findMatchingDelimiter(s string, start int, open, close byte) int {
	depth := 0
	for i := start; i < len(s); i++ {
		if s[i] == open {
			depth++
		} else if s[i] == close {
			depth--
			if depth == 0 {
				return i
			}
		}
	}
	return -1
}

func splitTopLevel(s string, sep byte) []string {
	var parts []string
	depth := 0
	start := 0
	for i := 0; i < len(s); i++ {
		switch s[i] {
		case '<', '(', '[':
			depth++
		case '>', ')', ']':
			if depth > 0 {
				depth--
			}
		default:
			if s[i] == sep && depth == 0 {
				parts = append(parts, s[start:i])
				start = i + 1
			}
		}
	}
	parts = append(parts, s[start:])
	return parts
}

// spliceLineContinuations performs C/C++ translation phase 2 by joining physical lines
// ending with a backslash followed by optional horizontal whitespace and \r\n or \n.
func spliceLineContinuations(src string) string {
	if !strings.ContainsRune(src, '\\') {
		return src
	}
	var b strings.Builder
	b.Grow(len(src))
	n := len(src)
	for i := 0; i < n; {
		if src[i] == '\\' {
			j := i + 1
			for j < n && (src[j] == ' ' || src[j] == '\t') {
				j++
			}
			if j < n && src[j] == '\r' && j+1 < n && src[j+1] == '\n' {
				i = j + 2
				continue
			}
			if j < n && src[j] == '\n' {
				i = j + 1
				continue
			}
		}
		b.WriteByte(src[i])
		i++
	}
	return b.String()
}

// stripDirectiveHash checks if line begins with a preprocessor directive prefix (# or digraph %:)
// after optional leading whitespace, returning the remaining text after the prefix.
func stripDirectiveHash(line string) (string, bool) {
	trimmed := strings.TrimSpace(line)
	if strings.HasPrefix(trimmed, "#") {
		return strings.TrimSpace(trimmed[1:]), true
	}
	if strings.HasPrefix(trimmed, "%:") {
		return strings.TrimSpace(trimmed[2:]), true
	}
	return "", false
}

func splitLeadingIdent(s string) (ident, rest string) {
	if len(s) == 0 || !isIdentStart(s[0]) {
		return "", s
	}
	i := 1
	for i < len(s) && isIdentCont(s[i]) {
		i++
	}
	return s[:i], s[i:]
}

// stripCComments strips // and /* */ comments while preserving line-comment terminating newlines
// and string literals. Per C/C++ translation phase 3, each block comment is replaced by a single
// space with no newlines so directives split by multi-line comments (e.g. `#/*\n*/include`) stay
// on one logical line.
func stripCComments(src string) string {
	var b strings.Builder
	b.Grow(len(src))
	n := len(src)
	inStr := byte(0)
	for i := 0; i < n; {
		if inStr != 0 {
			c := src[i]
			b.WriteByte(c)
			if c == '\\' && i+1 < n {
				b.WriteByte(src[i+1])
				i += 2
				continue
			}
			if c == inStr {
				inStr = 0
			}
			i++
			continue
		}
		if src[i] == '"' || src[i] == '\'' {
			inStr = src[i]
			b.WriteByte(src[i])
			i++
			continue
		}
		if i+1 < n && src[i] == '/' && src[i+1] == '/' {
			i += 2
			for i < n && src[i] != '\n' {
				i++
			}
			continue
		}
		if i+1 < n && src[i] == '/' && src[i+1] == '*' {
			b.WriteByte(' ')
			i += 2
			for i+1 < n && !(src[i] == '*' && src[i+1] == '/') {
				i++
			}
			if i+1 < n {
				i += 2
			} else {
				i = n
			}
			continue
		}
		b.WriteByte(src[i])
		i++
	}
	return b.String()
}

// stripPreprocessorDefines replaces #define directives with empty lines so baseline macro
// templates defining __global__ / __tile_global__ helpers are not misparsed as top-level
// kernel declarations. Assumes spliceLineContinuations has already been applied.
func stripPreprocessorDefines(src string) string {
	lines := strings.Split(src, "\n")
	for i, line := range lines {
		rest, isDir := stripDirectiveHash(line)
		if !isDir {
			continue
		}
		dirName, _ := splitLeadingIdent(rest)
		if dirName == "define" {
			lines[i] = ""
		}
	}
	return strings.Join(lines, "\n")
}

type preprocessorDefine struct {
	Name       string
	Params     string
	IsFuncLike bool
	Body       string
	Normalized string
}

func extractPreprocessorDirectives(src string) (defines []preprocessorDefine, undefs []string) {
	clean := stripCComments(spliceLineContinuations(src))
	for _, line := range strings.Split(clean, "\n") {
		rest, isDir := stripDirectiveHash(line)
		if !isDir {
			continue
		}
		dirName, after := splitLeadingIdent(rest)
		switch dirName {
		case "define":
			after = strings.TrimLeft(after, " \t\r")
			name, tail := splitLeadingIdent(after)
			if name == "" {
				continue
			}
			var params string
			var isFunc bool
			var body string
			if strings.HasPrefix(tail, "(") {
				isFunc = true
				end := findMatchingDelimiter(tail, 0, '(', ')')
				if end > 0 {
					params = strings.Join(strings.Fields(tail[1:end]), " ")
					body = strings.TrimSpace(tail[end+1:])
				} else {
					body = strings.TrimSpace(tail)
				}
			} else {
				body = strings.TrimSpace(tail)
			}
			norm := name
			if isFunc {
				norm += "(" + params + ")"
			}
			norm += "=" + strings.Join(strings.Fields(body), " ")
			defines = append(defines, preprocessorDefine{
				Name:       name,
				Params:     params,
				IsFuncLike: isFunc,
				Body:       body,
				Normalized: norm,
			})
		case "undef":
			after = strings.TrimLeft(after, " \t\r")
			name, _ := splitLeadingIdent(after)
			if name != "" {
				undefs = append(undefs, name)
			}
		}
	}
	return defines, undefs
}

func isReservedSignatureMacroName(name string) bool {
	if isCTypeKeyword(name) {
		return true
	}
	switch name {
	case "__global__", "__tile_global__", "__device__", "__host__",
		"__forceinline__", "__noinline__", "__launch_bounds__", "__cluster_dims__",
		"__attribute__", "__declspec", "__restrict__", "__restrict", "restrict",
		"extern", "template", "typename", "class", "struct", "enum", "union",
		"typedef", "using", "namespace", "const", "volatile", "static", "inline",
		"constexpr", "void", "auto", "alignas", "decltype", "sizeof", "return",
		"if", "else", "for", "while", "do", "switch", "case", "default",
		"break", "continue", "goto", "try", "catch", "throw", "new", "delete",
		"true", "false", "nullptr", "NULL", "C":
		return true
	default:
		return false
	}
}

func collectSignatureIdentifiers(sigs []KernelSignature) map[string]struct{} {
	ids := make(map[string]struct{})
	addIdentsFromExpr := func(expr string) {
		for _, tok := range tokenizeTypeExpr(expr) {
			if isIdentWord(tok) {
				ids[tok] = struct{}{}
			}
		}
	}
	for _, sig := range sigs {
		if sig.Name != "" {
			ids[sig.Name] = struct{}{}
		}
		addIdentsFromExpr(sig.ReturnType)
		addIdentsFromExpr(sig.TemplateParams)
		for _, p := range sig.Params {
			addIdentsFromExpr(p.NormalizedType)
			if p.Name != "" {
				ids[p.Name] = struct{}{}
			}
		}
	}
	return ids
}

func bodyContainsKernelEntryTokens(body string) (string, bool) {
	if strings.Contains(body, "##") {
		return "##", true
	}
	if strings.Contains(body, "%:%:") {
		return "%:%:", true
	}
	if strings.Contains(body, "%:") {
		return "%:", true
	}
	n := len(body)
	for i := 0; i < n; {
		if isIdentStart(body[i]) {
			j := i + 1
			for j < n && isIdentCont(body[j]) {
				j++
			}
			word := body[i:j]
			switch word {
			case "__global__", "__tile_global__", "extern":
				return word, true
			}
			i = j
			continue
		}
		i++
	}
	return "", false
}

func countWordOccurrences(src, word string) int {
	count := 0
	for i := 0; i+len(word) <= len(src); i++ {
		if matchWordAt(src, i, word) {
			count++
			i += len(word) - 1
		}
	}
	return count
}

// verifyPreprocessorSignatureLock ensures candidateSource cannot use #define or #undef
// to shadow C/CUDA qualifiers, types, or locked kernel identifiers, or synthesize hidden
// __global__/__tile_global__/extern declarations.
func verifyPreprocessorSignatureLock(baselineSource, candidateSource string, baseSigs []KernelSignature) error {
	baseDefs, _ := extractPreprocessorDirectives(baselineSource)
	candDefs, candUndefs := extractPreprocessorDirectives(candidateSource)

	lockedIdents := collectSignatureIdentifiers(baseSigs)

	baseDefNorms := make(map[string]struct{}, len(baseDefs))
	baseKernelMacros := make(map[string]struct{})
	for _, d := range baseDefs {
		baseDefNorms[d.Normalized] = struct{}{}
		if _, hasEntry := bodyContainsKernelEntryTokens(d.Body); hasEntry {
			baseKernelMacros[d.Name] = struct{}{}
		}
	}

	for _, d := range candDefs {
		if isReservedSignatureMacroName(d.Name) {
			return fmt.Errorf("%w: #define %q shadows reserved CUDA/C++ keyword or type", ErrSignatureMismatch, d.Name)
		}
		if _, locked := lockedIdents[d.Name]; locked {
			return fmt.Errorf("%w: #define %q shadows locked kernel signature identifier", ErrSignatureMismatch, d.Name)
		}
		if _, sameAsBaseline := baseDefNorms[d.Normalized]; !sameAsBaseline {
			if tok, bad := bodyContainsKernelEntryTokens(d.Body); bad {
				return fmt.Errorf("%w: #define %q contains forbidden kernel-entry or token-pasting token %q", ErrSignatureMismatch, d.Name, tok)
			}
		}
	}

	for _, name := range candUndefs {
		if isReservedSignatureMacroName(name) {
			return fmt.Errorf("%w: #undef %q targets reserved CUDA/C++ keyword or type", ErrSignatureMismatch, name)
		}
		if _, locked := lockedIdents[name]; locked {
			return fmt.Errorf("%w: #undef %q targets locked kernel signature identifier", ErrSignatureMismatch, name)
		}
	}

	if len(baseKernelMacros) > 0 {
		baseCode := stripPreprocessorDefines(stripCComments(spliceLineContinuations(baselineSource)))
		candCode := stripPreprocessorDefines(stripCComments(spliceLineContinuations(candidateSource)))
		for macroName := range baseKernelMacros {
			if countWordOccurrences(candCode, macroName) > countWordOccurrences(baseCode, macroName) {
				return fmt.Errorf("%w: candidate adds invocation of kernel-defining macro %q", ErrSignatureMismatch, macroName)
			}
		}
	}
	return nil
}

// ---------------------------------------------------------------------------
// Log Sanitization
// ---------------------------------------------------------------------------

var (
	bearerHeaderRe  = regexp.MustCompile(`(?i)(authorization\s*:\s*bearer\s+)([^\s"';]+)`)
	sessionCookieRe = regexp.MustCompile(`(` + SessionCookieName + `=)([^\s;"']+)`)
)

// SanitizeLog strips control characters, redacts any provided secrets as well as
// bearer/session-cookie patterns, and caps the output to maxBytes (default 16 KiB).
func SanitizeLog(raw string, maxBytes int, secrets ...string) string {
	if maxBytes <= 0 {
		maxBytes = DefaultMaxLogBytes
	}
	s := raw
	for _, secret := range secrets {
		if secret != "" {
			s = strings.ReplaceAll(s, secret, "[REDACTED]")
		}
	}
	s = bearerHeaderRe.ReplaceAllString(s, "${1}[REDACTED]")
	s = sessionCookieRe.ReplaceAllString(s, "${1}[REDACTED]")

	// Strip null bytes and non-printable control characters except \n, \r, \t.
	var clean strings.Builder
	clean.Grow(min(len(s), maxBytes))
	for _, r := range s {
		if r == '\n' || r == '\r' || r == '\t' || r >= 0x20 {
			clean.WriteRune(r)
		}
	}
	out := clean.String()
	if len(out) <= maxBytes {
		return out
	}

	const suffix = "\n...[truncated]"
	if maxBytes <= len(suffix) {
		limit := maxBytes
		for limit > 0 && !utf8.RuneStart(out[limit]) {
			limit--
		}
		return out[:limit]
	}
	limit := maxBytes - len(suffix)
	for limit > 0 && !utf8.RuneStart(out[limit]) {
		limit--
	}
	return out[:limit] + suffix
}
