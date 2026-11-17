package tracecontract

// isValidSemver reports whether v is a valid semantic version string matching
// golang.org/x/mod/semver.IsValid ("vMAJOR[.MINOR[.PATCH]][-PRERELEASE][+BUILD]").
func isValidSemver(v string) bool {
	_, ok := parseSemver(v)
	return ok
}

// compareSemver compares two semantic version strings according to Semantic
// Versioning 2.0.0 (matching golang.org/x/mod/semver.Compare). Invalid versions
// are considered less than valid versions and equal to each other.
func compareSemver(v, w string) int {
	pv, ok1 := parseSemver(v)
	pw, ok2 := parseSemver(w)
	if !ok1 && !ok2 {
		return 0
	}
	if !ok1 {
		return -1
	}
	if !ok2 {
		return +1
	}
	if c := compareNumericIdent(pv.major, pw.major); c != 0 {
		return c
	}
	if c := compareNumericIdent(pv.minor, pw.minor); c != 0 {
		return c
	}
	if c := compareNumericIdent(pv.patch, pw.patch); c != 0 {
		return c
	}
	if pv.prerelease == pw.prerelease {
		return 0
	}
	if pv.prerelease == "" {
		return +1
	}
	if pw.prerelease == "" {
		return -1
	}
	return comparePrerelease(pv.prerelease, pw.prerelease)
}

type parsedSemver struct {
	major      string
	minor      string
	patch      string
	prerelease string
}

func parseSemver(v string) (parsedSemver, bool) {
	var p parsedSemver
	if len(v) < 2 || v[0] != 'v' {
		return p, false
	}
	var ok bool
	p.major, v, ok = parseNum(v[1:])
	if !ok {
		return p, false
	}
	if v == "" {
		p.minor = "0"
		p.patch = "0"
		return p, true
	}
	if v[0] != '.' {
		p.minor = "0"
		p.patch = "0"
	} else {
		p.minor, v, ok = parseNum(v[1:])
		if !ok {
			return p, false
		}
		if v == "" || v[0] != '.' {
			p.patch = "0"
		} else {
			p.patch, v, ok = parseNum(v[1:])
			if !ok {
				return p, false
			}
		}
	}
	if len(v) > 0 && v[0] == '-' {
		p.prerelease, v, ok = parsePrerelease(v[1:])
		if !ok {
			return p, false
		}
	}
	if len(v) > 0 && v[0] == '+' {
		if !validBuild(v[1:]) {
			return p, false
		}
		v = ""
	}
	if v != "" {
		return p, false
	}
	return p, true
}

func parseNum(v string) (num, rest string, ok bool) {
	i := 0
	for i < len(v) && v[i] >= '0' && v[i] <= '9' {
		i++
	}
	if i == 0 {
		return "", "", false
	}
	if i > 1 && v[0] == '0' {
		return "", "", false
	}
	return v[:i], v[i:], true
}

func parsePrerelease(v string) (pre, rest string, ok bool) {
	end := len(v)
	for i := 0; i < len(v); i++ {
		if v[i] == '+' {
			end = i
			break
		}
	}
	pre = v[:end]
	rest = v[end:]
	if pre == "" {
		return "", "", false
	}
	start := 0
	for i := 0; i <= len(pre); i++ {
		if i == len(pre) || pre[i] == '.' {
			part := pre[start:i]
			if part == "" || !isIdent(part) || (isAllDigits(part) && len(part) > 1 && part[0] == '0') {
				return "", "", false
			}
			start = i + 1
		}
	}
	return pre, rest, true
}

func validBuild(b string) bool {
	if b == "" {
		return false
	}
	start := 0
	for i := 0; i <= len(b); i++ {
		if i == len(b) || b[i] == '.' {
			part := b[start:i]
			if part == "" || !isIdent(part) {
				return false
			}
			start = i + 1
		}
	}
	return true
}

func isIdent(s string) bool {
	for i := 0; i < len(s); i++ {
		c := s[i]
		if !((c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '-') {
			return false
		}
	}
	return true
}

func isAllDigits(s string) bool {
	for i := 0; i < len(s); i++ {
		if s[i] < '0' || s[i] > '9' {
			return false
		}
	}
	return len(s) > 0
}

func compareNumericIdent(x, y string) int {
	if x == y {
		return 0
	}
	if len(x) != len(y) {
		if len(x) < len(y) {
			return -1
		}
		return +1
	}
	if x < y {
		return -1
	}
	return +1
}

func comparePrerelease(x, y string) int {
	for x != "" && y != "" {
		var px, py string
		px, x = nextIdent(x)
		py, y = nextIdent(y)
		if px == py {
			continue
		}
		dx, dy := isAllDigits(px), isAllDigits(py)
		switch {
		case dx && dy:
			return compareNumericIdent(px, py)
		case dx:
			return -1
		case dy:
			return +1
		case px < py:
			return -1
		default:
			return +1
		}
	}
	if x == "" {
		return -1
	}
	return +1
}

func nextIdent(s string) (part, rest string) {
	for i := 0; i < len(s); i++ {
		if s[i] == '.' {
			return s[:i], s[i+1:]
		}
	}
	return s, ""
}
