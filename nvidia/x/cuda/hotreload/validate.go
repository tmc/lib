package hotreload

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"path/filepath"
	"slices"
	"strings"
)

// DefaultMaxLogBytes is the default cap applied by [SanitizeLog].
const DefaultMaxLogBytes = 16 << 10

// CompileOptions configures source and flag validation prior to NVRTC compilation.
type CompileOptions struct {
	// AllowedIncludes is the explicit allowlist of header names permitted in
	// #include directives (e.g. "cuda_tile.h").
	AllowedIncludes []string

	// BundledIncludeDir is the single directory permitted for -I / --include-path
	// flags. When empty, all include-path flags are rejected.
	BundledIncludeDir string

	// Flags are the NVRTC compiler flags to validate.
	Flags []string

	// MaxLogBytes caps sanitized compiler log output. Zero selects DefaultMaxLogBytes.
	MaxLogBytes int
}

// SourceSHA256 returns the lowercase hexadecimal SHA-256 digest of src.
func SourceSHA256(src string) string {
	sum := sha256.Sum256([]byte(src))
	return hex.EncodeToString(sum[:])
}

// ValidateSource checks src and opts.Flags against the NVRTC input policy and
// returns the source SHA-256 hex digest on success.
//
// It rejects #include directives with absolute paths, parent-directory
// traversal (".."), or headers outside opts.AllowedIncludes, as well as any
// compiler flag not in the fixed allowlist.
func ValidateSource(src string, opts CompileOptions) (string, error) {
	if err := validateIncludes(src, opts.AllowedIncludes); err != nil {
		return "", err
	}
	if err := ValidateFlags(opts.Flags, opts.BundledIncludeDir); err != nil {
		return "", err
	}
	return SourceSHA256(src), nil
}

func validateIncludes(src string, allowed []string) error {
	lines := strings.Split(src, "\n")
	for lineNo, raw := range lines {
		line := strings.TrimSpace(raw)
		if !strings.HasPrefix(line, "#") {
			continue
		}
		rest := strings.TrimSpace(line[1:])
		if !strings.HasPrefix(rest, "include") {
			continue
		}
		after := rest[len("include"):]
		if len(after) > 0 && after[0] != ' ' && after[0] != '\t' && after[0] != '<' && after[0] != '"' {
			continue
		}
		arg := strings.TrimSpace(after)
		if arg == "" {
			return fmt.Errorf("hotreload: line %d: empty #include directive", lineNo+1)
		}
		var hdr string
		var angled bool
		switch arg[0] {
		case '<':
			angled = true
			end := strings.IndexByte(arg[1:], '>')
			if end < 0 {
				return fmt.Errorf("hotreload: line %d: unterminated #include <...>", lineNo+1)
			}
			hdr = arg[1 : 1+end]
		case '"':
			end := strings.IndexByte(arg[1:], '"')
			if end < 0 {
				return fmt.Errorf("hotreload: line %d: unterminated #include \"...\"", lineNo+1)
			}
			hdr = arg[1 : 1+end]
		default:
			return fmt.Errorf("hotreload: line %d: computed #include %q is not allowed", lineNo+1, arg)
		}

		if err := validateIncludePath(hdr, angled, allowed); err != nil {
			return fmt.Errorf("hotreload: line %d: %w", lineNo+1, err)
		}
	}
	return nil
}

func validateIncludePath(hdr string, angled bool, allowed []string) error {
	if hdr == "" {
		return fmt.Errorf("empty #include path")
	}
	if strings.ContainsRune(hdr, '\x00') {
		return fmt.Errorf("#include path contains NUL byte")
	}
	if strings.HasPrefix(hdr, "/") || strings.HasPrefix(hdr, `\`) || (len(hdr) >= 2 && hdr[1] == ':') {
		return fmt.Errorf("#include absolute path %q is not allowed", hdr)
	}
	norm := strings.ReplaceAll(hdr, `\`, "/")
	for _, seg := range strings.Split(norm, "/") {
		if seg == ".." {
			return fmt.Errorf("#include parent traversal %q is not allowed", hdr)
		}
	}
	if slices.Contains(allowed, hdr) {
		return nil
	}
	if angled {
		return fmt.Errorf("angled #include <%s> is not in allowlist", hdr)
	}
	return fmt.Errorf("#include %q is not in allowlist", hdr)
}

const shellMetachars = ";|&$`><(){}\n\r\x00"

// ValidateFlags checks each NVRTC flag against a fixed allowlist.
// It rejects --options-file, shell metacharacters, unknown flags, and -I paths
// outside bundledIncludeDir.
func ValidateFlags(flags []string, bundledIncludeDir string) error {
	for i := 0; i < len(flags); i++ {
		f := flags[i]
		if f == "" {
			return fmt.Errorf("hotreload: empty compiler flag")
		}
		if strings.ContainsAny(f, shellMetachars) {
			return fmt.Errorf("hotreload: compiler flag %q contains disallowed characters", f)
		}
		if f == "--options-file" || f == "-optf" ||
			strings.HasPrefix(f, "--options-file=") || strings.HasPrefix(f, "-optf=") {
			return fmt.Errorf("hotreload: compiler flag %q is not allowed", f)
		}

		if f == "-I" || f == "--include-path" {
			if i+1 >= len(flags) {
				return fmt.Errorf("hotreload: %s requires a directory argument", f)
			}
			i++
			if err := validateIncludeDir(flags[i], bundledIncludeDir); err != nil {
				return err
			}
			continue
		}
		if dir, ok := strings.CutPrefix(f, "-I"); ok {
			if err := validateIncludeDir(dir, bundledIncludeDir); err != nil {
				return err
			}
			continue
		}
		if dir, ok := strings.CutPrefix(f, "--include-path="); ok {
			if err := validateIncludeDir(dir, bundledIncludeDir); err != nil {
				return err
			}
			continue
		}

		if !isAllowedFlag(f) {
			return fmt.Errorf("hotreload: compiler flag %q is not in allowlist", f)
		}
	}
	return nil
}

func validateIncludeDir(dir, bundled string) error {
	if bundled == "" {
		return fmt.Errorf("hotreload: include path %q rejected: no bundled include directory configured", dir)
	}
	if strings.ContainsAny(dir, shellMetachars) {
		return fmt.Errorf("hotreload: include path %q contains disallowed characters", dir)
	}
	if strings.Contains(dir, "..") {
		return fmt.Errorf("hotreload: include path %q contains parent traversal", dir)
	}
	cleanDir := filepath.Clean(dir)
	cleanBundled := filepath.Clean(bundled)
	if cleanDir != cleanBundled {
		return fmt.Errorf("hotreload: include path %q outside bundled directory %q", dir, bundled)
	}
	return nil
}

func isAllowedFlag(f string) bool {
	switch f {
	case "--std=c++11", "--std=c++14", "--std=c++17", "--std=c++20",
		"-std=c++11", "-std=c++14", "-std=c++17", "-std=c++20",
		"--use_fast_math", "-use_fast_math",
		"--fmad=true", "--fmad=false", "-fmad=true", "-fmad=false",
		"--ftz=true", "--ftz=false", "-ftz=true", "-ftz=false",
		"--prec-div=true", "--prec-div=false",
		"--prec-sqrt=true", "--prec-sqrt=false",
		"--lineinfo", "-lineinfo",
		"--device-debug", "-G",
		"--restrict", "-restrict",
		"--relocatable-device-code=true", "--relocatable-device-code=false",
		"-rdc=true", "-rdc=false",
		"--default-device", "-default-device":
		return true
	}
	for _, prefix := range []string{"--gpu-architecture=", "-arch="} {
		if v, ok := strings.CutPrefix(f, prefix); ok {
			return isSafeArch(v)
		}
	}
	for _, prefix := range []string{"--maxrregcount=", "-maxrregcount="} {
		if v, ok := strings.CutPrefix(f, prefix); ok {
			return isDigits(v)
		}
	}
	if def, ok := strings.CutPrefix(f, "-D"); ok {
		return isSafeDefine(def)
	}
	return false
}

func isSafeArch(v string) bool {
	if !strings.HasPrefix(v, "sm_") && !strings.HasPrefix(v, "compute_") {
		return false
	}
	for i := 0; i < len(v); i++ {
		c := v[i]
		if !((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_') {
			return false
		}
	}
	return true
}

func isDigits(v string) bool {
	if v == "" {
		return false
	}
	for i := 0; i < len(v); i++ {
		if v[i] < '0' || v[i] > '9' {
			return false
		}
	}
	return true
}

func isSafeDefine(def string) bool {
	if def == "" {
		return false
	}
	name, val, hasVal := strings.Cut(def, "=")
	if name == "" {
		return false
	}
	for i := 0; i < len(name); i++ {
		c := name[i]
		if !((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9' && i > 0) || c == '_') {
			return false
		}
	}
	if !hasVal {
		return true
	}
	for i := 0; i < len(val); i++ {
		c := val[i]
		if c < 0x20 || c == 0x7f || strings.ContainsRune(shellMetachars, rune(c)) {
			return false
		}
	}
	return true
}

// SanitizeLog strips ANSI escape sequences and control characters (preserving
// '\n' and '\t') from compiler log output and caps the result to maxBytes.
// When maxBytes <= 0, [DefaultMaxLogBytes] is used.
func SanitizeLog(raw string, maxBytes int) string {
	if maxBytes <= 0 {
		maxBytes = DefaultMaxLogBytes
	}
	var b strings.Builder
	b.Grow(min(len(raw), maxBytes))
	for i := 0; i < len(raw); i++ {
		c := raw[i]
		if c == 0x1b && i+1 < len(raw) && raw[i+1] == '[' {
			// Skip CSI ANSI escape sequence (ESC [ ... final byte 0x40..0x7e).
			i += 2
			for i < len(raw) && (raw[i] < 0x40 || raw[i] > 0x7e) {
				i++
			}
			continue
		}
		if c == '\r' {
			continue
		}
		if c == '\n' || c == '\t' || (c >= 0x20 && c != 0x7f) {
			b.WriteByte(c)
		}
	}
	clean := b.String()
	if len(clean) <= maxBytes {
		return clean
	}
	const suffix = "\n... (truncated)"
	if maxBytes <= len(suffix) {
		return clean[:maxBytes]
	}
	return clean[:maxBytes-len(suffix)] + suffix
}
