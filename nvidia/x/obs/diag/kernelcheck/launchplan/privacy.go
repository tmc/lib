package launchplan

import (
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/user"
	"path"
	"regexp"
	"strings"
)

// An Identity is what a bundle must not name: the producing user's home
// directory, user name and host name (SLICE1 §20).
type Identity struct {
	Home, User, Host string
}

// CurrentIdentity returns the identity of the running process.
func CurrentIdentity() Identity {
	id := Identity{Home: os.Getenv("HOME"), User: os.Getenv("USER")}
	if u, err := user.Current(); err == nil {
		if id.User == "" {
			id.User = u.Username
		}
		if id.Home == "" {
			id.Home = u.HomeDir
		}
	}
	id.Host, _ = os.Hostname()
	return id
}

// residual reports the first of id's names s contains, case-insensitively,
// counting only names of three or more characters (SLICE1 §20.2 step 5).
func (id Identity) residual(s string) string {
	ls := strings.ToLower(s)
	names := []string{id.Home, id.User, id.Host}
	if short, _, ok := strings.Cut(id.Host, "."); ok {
		names = append(names, short)
	}
	for _, n := range names {
		if len(n) >= 3 && strings.Contains(ls, strings.ToLower(n)) {
			return n
		}
	}
	return ""
}

// hexPayload names the keys whose values are hex-encoded bytes (a write's
// payload, a fill's pattern, a literal parameter field). Their decoded bytes
// are scanned, since a host-built table can hold an ASCII path.
var hexPayload = map[string]bool{"hex": true, "pattern_hex": true}

// digest matches a sha256 digest, prefixed or bare. Digests are skipped:
// a user name made of hex letters would otherwise match inside a random
// digest now and then (SLICE1 §20.4).
var digest = regexp.MustCompile(`(sha256:)?[0-9a-f]{64}`)

// CheckStrings walks a JSON document and fails if any string in it, key or
// value, names id. Digests are skipped and hex payloads are decoded and
// scanned as bytes (SLICE1 §20.4, what the residual check scans). A bundle
// is never written with such a string: there is no normalization to fall
// back on, so the check fails closed.
func CheckStrings(raw []byte, id Identity) error {
	var v any
	if err := json.Unmarshal(raw, &v); err != nil {
		return err
	}
	var errs []error
	var walk func(where, key string, v any)
	walk = func(where, key string, v any) {
		switch v := v.(type) {
		case string:
			text := v
			if hexPayload[key] {
				b, err := hex.DecodeString(v)
				if err != nil {
					errs = append(errs, fmt.Errorf("%s: %v", where, err))
					return
				}
				text = string(b)
			} else {
				text = digest.ReplaceAllString(v, "")
			}
			if n := id.residual(text); n != "" {
				errs = append(errs, fmt.Errorf("%s names %q", where, n))
			}
		case map[string]any:
			for k, x := range v {
				if n := id.residual(k); n != "" {
					errs = append(errs, fmt.Errorf("%s: key names %q", where, n))
				}
				walk(where+"."+k, k, x)
			}
		case []any:
			for i, x := range v {
				walk(fmt.Sprintf("%s[%d]", where, i), key, x)
			}
		}
	}
	walk("$", "", v)
	return errors.Join(errs...)
}

// checkFile checks a manifest file field: a relative path inside the
// bundle, with no leading slash, no "..", and no "~".
func checkFile(f string) error {
	if f == "" || strings.HasPrefix(f, "/") || strings.Contains(f, "~") || strings.Contains(f, "\\") || path.Clean(f) != f || strings.HasPrefix(f, "../") || f == ".." {
		return fmt.Errorf("file %q is not a relative bundle path", f)
	}
	for _, seg := range strings.Split(f, "/") {
		if seg == ".." || seg == "." {
			return fmt.Errorf("file %q is not a relative bundle path", f)
		}
	}
	return nil
}

// checkName checks a tensor name, which becomes a file name in the bundle.
func checkName(n string) error {
	if n == "" || n == "." || n == ".." || strings.ContainsAny(n, "/\\~") {
		return fmt.Errorf("tensor name %q cannot name a bundle file", n)
	}
	return nil
}
