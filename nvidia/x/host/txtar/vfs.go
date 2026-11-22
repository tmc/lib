package txtar

import (
	"bytes"
	"cmp"
	"errors"
	"fmt"
	"path"
	"slices"
	"strings"
	"sync"
)

// Sentinel errors returned by [VFS] operations. Callers should inspect errors
// with [errors.Is].
var (
	ErrNotFound         = errors.New("file not found")
	ErrReadOnly         = errors.New("file is read-only")
	ErrDerived          = errors.New("file is derived")
	ErrNotDerived       = errors.New("file is not derived")
	ErrRevMismatch      = errors.New("revision mismatch")
	ErrInvalidRev       = errors.New("invalid revision")
	ErrInvalidPath      = errors.New("invalid path")
	ErrInvalidRange     = errors.New("invalid line range")
	ErrAnchorMismatch   = errors.New("expected old text mismatch")
	ErrOverlappingEdits = errors.New("overlapping edits")
	ErrSyntaxGate       = errors.New("syntax gate rejected edit")
	ErrGuardRejected    = errors.New("guard rejected edit")
)

// Mode controls how a virtual file in a [VFS] may be modified.
type Mode string

const (
	// ModeWritable allows edits via [VFS.EditLines] and [VFS.ApplyBytes].
	ModeWritable Mode = "writable"
	// ModeReadOnly allows reading, listing, and diffing, but rejects all writes.
	ModeReadOnly Mode = "readonly"
	// ModeDerived allows server-side updates via [VFS.SetDerived] only.
	ModeDerived Mode = "derived"
)

// SyntaxGate controls how findings from a syntax checker affect an edit.
type SyntaxGate string

const (
	// GateStrict rejects edits when the syntax checker reports any error,
	// unless [EditOptions.AllowSyntaxError] is set.
	GateStrict SyntaxGate = "strict"
	// GateWarn admits edits even when the syntax checker reports errors,
	// surfacing them in [EditResult.SyntaxErrors].
	GateWarn SyntaxGate = "warn"
	// GateOff skips running the syntax checker for the path.
	GateOff SyntaxGate = "off"
)

// Policy configures the access mode, syntax gate, and language tag for a path
// or path pattern in a [VFS].
type Policy struct {
	Mode       Mode       `json:"mode"`
	SyntaxGate SyntaxGate `json:"syntax_gate,omitempty"`
	Lang       string     `json:"lang,omitempty"`
}

// CheckSeverity classifies a finding in a [CheckReport].
type CheckSeverity string

const (
	SeverityError   CheckSeverity = "error"
	SeverityWarning CheckSeverity = "warning"
	SeverityInfo    CheckSeverity = "info"
)

// CheckFinding describes one syntax error, warning, or guard violation.
type CheckFinding struct {
	Line     int           `json:"line,omitempty"`
	Column   int           `json:"column,omitempty"`
	Severity CheckSeverity `json:"severity"`
	Code     string        `json:"code,omitempty"`
	Message  string        `json:"message"`
}

// CheckReport is returned by a [CheckFunc] syntax checker or policy guard.
type CheckReport struct {
	Errors   []CheckFinding `json:"errors,omitempty"`
	Warnings []CheckFinding `json:"warnings,omitempty"`
}

// HasErrors reports whether r contains at least one error finding.
func (r CheckReport) HasErrors() bool {
	return len(r.Errors) > 0
}

// CheckFunc inspects a proposed file mutation from oldSrc to newSrc at path.
// It is used for both syntax checkers and policy guards.
type CheckFunc func(path string, oldSrc, newSrc []byte) (CheckReport, error)

// VFSOption configures optional defaults on a [VFS] created by [NewVFS].
type VFSOption func(*VFS)

// WithSyntaxChecker configures the default syntax checker run on edits when
// [EditOptions.SyntaxChecker] is nil.
func WithSyntaxChecker(fn CheckFunc) VFSOption {
	return func(v *VFS) {
		v.syntaxChecker = fn
	}
}

// WithGuard appends a policy guard hook that runs on every writable edit.
// Guard errors are always blocking and are not bypassed by [GateWarn],
// [GateOff], or [EditOptions.AllowSyntaxError].
func WithGuard(fn CheckFunc) VFSOption {
	return func(v *VFS) {
		if fn != nil {
			v.guards = append(v.guards, fn)
		}
	}
}

// FileInfo describes a virtual file at the current workspace revision.
type FileInfo struct {
	Path   string `json:"path"`
	Mode   Mode   `json:"mode"`
	Lang   string `json:"lang,omitempty"`
	Rev    uint64 `json:"rev"`
	Bytes  int    `json:"bytes"`
	SHA256 string `json:"sha256"`
}

// ReadResult is returned by [VFS.Read].
type ReadResult struct {
	Path       string `json:"path"`
	Mode       Mode   `json:"mode"`
	Lang       string `json:"lang,omitempty"`
	Text       string `json:"text"`
	StartLine  int    `json:"start_line"`
	EndLine    int    `json:"end_line"`
	TotalLines int    `json:"total_lines"`
	Rev        uint64 `json:"rev"`
	SHA256     string `json:"sha256"` // SHA-256 hex digest of the full file content
}

// LineEdit describes an atomic 1-based inclusive line replacement [StartLine, EndLine].
//
// If EndLine >= StartLine, lines StartLine..EndLine are replaced with NewText
// (empty NewText deletes those lines).
// If EndLine == StartLine-1 (for example StartLine=1, EndLine=0 to insert at
// the top of the file, or StartLine=totalLines+1, EndLine=totalLines to append),
// NewText is inserted before StartLine without removing existing lines.
//
// If ExpectedOld is non-empty, the current text in [StartLine, EndLine] must
// match ExpectedOld (tolerating a single trailing newline difference) or the
// edit fails with [ErrAnchorMismatch].
type LineEdit struct {
	StartLine   int    `json:"start_line"`
	EndLine     int    `json:"end_line"`
	ExpectedOld string `json:"expected_old,omitempty"`
	NewText     string `json:"new_text"`
}

// EditOptions customizes a single [VFS.EditLines] or [VFS.ApplyBytes] call.
type EditOptions struct {
	// AllowSyntaxError permits an edit to commit even when SyntaxGate is
	// GateStrict and the syntax checker reports errors. It never bypasses
	// policy guards.
	AllowSyntaxError bool

	// SyntaxChecker overrides the VFS default syntax checker for this call.
	SyntaxChecker CheckFunc

	// Guard runs in addition to any VFS-level guards for this call.
	Guard CheckFunc
}

// EditResult is returned by [VFS.EditLines] and [VFS.ApplyBytes].
// When an edit is rejected by a syntax gate or guard, EditResult is still
// populated with Path, OldRev, UnifiedDiff, SyntaxErrors, GuardErrors, and
// Warnings so callers can surface structured diagnostics.
type EditResult struct {
	Path         string         `json:"path"`
	OldRev       uint64         `json:"old_rev"`
	NewRev       uint64         `json:"new_rev"`
	SHA256       string         `json:"sha256"`
	Bytes        int            `json:"bytes"`
	UnifiedDiff  string         `json:"unified_diff"`
	SyntaxErrors []CheckFinding `json:"syntax_errors,omitempty"`
	GuardErrors  []CheckFinding `json:"guard_errors,omitempty"`
	Warnings     []CheckFinding `json:"warnings,omitempty"`
}

type fileState struct {
	path   string
	data   []byte // immutable once stored
	sha256 string
	policy Policy
}

type revision struct {
	files map[string]*fileState
}

type policyRule struct {
	pattern string
	policy  Policy
}

// VFS is a thread-safe, revisioned in-memory txtar workspace.
// Construct a VFS with [NewVFS].
type VFS struct {
	mu            sync.RWMutex
	revs          []revision
	exactPolicies map[string]Policy
	patternRules  []policyRule
	syntaxChecker CheckFunc
	guards        []CheckFunc
}

// NewVFS constructs a [VFS] seeded from archive at revision 0.
//
// Files present in seed without an explicit policy default to [ModeReadOnly]
// and [GateStrict]. Keys in policies may be exact relative POSIX paths,
// directory prefixes ending in "/" (e.g. "compiled/"), or [path.Match]
// patterns (e.g. "compiled/*.ptx"). Exact policies take precedence over
// patterns; among matching patterns, the longest pattern wins.
func NewVFS(seed *Archive, policies map[string]Policy, opts ...VFSOption) (*VFS, error) {
	v := &VFS{
		exactPolicies: make(map[string]Policy),
	}
	for _, opt := range opts {
		if opt != nil {
			opt(v)
		}
	}

	for rawKey, pol := range policies {
		normPol, err := normalizePolicy(pol, "")
		if err != nil {
			return nil, fmt.Errorf("policy %q: %w", rawKey, err)
		}
		if isPatternKey(rawKey) {
			if err := validatePatternKey(rawKey); err != nil {
				return nil, fmt.Errorf("policy %q: %w", rawKey, err)
			}
			v.patternRules = append(v.patternRules, policyRule{
				pattern: rawKey,
				policy:  normPol,
			})
			continue
		}
		clean, err := cleanVFSPath(rawKey)
		if err != nil {
			return nil, fmt.Errorf("policy %q: %w", rawKey, err)
		}
		if normPol.Lang == "" {
			normPol.Lang = inferLang(clean)
		}
		v.exactPolicies[clean] = normPol
	}
	// Deterministic pattern precedence: longest first, then lexicographical.
	slices.SortFunc(v.patternRules, func(a, b policyRule) int {
		if c := cmp.Compare(len(b.pattern), len(a.pattern)); c != 0 {
			return c
		}
		return cmp.Compare(a.pattern, b.pattern)
	})

	rev0 := revision{
		files: make(map[string]*fileState),
	}
	if seed != nil {
		for _, f := range seed.Files {
			clean, err := cleanVFSPath(f.Name)
			if err != nil {
				return nil, fmt.Errorf("seed file %q: %w", f.Name, err)
			}
			if _, exists := rev0.files[clean]; exists {
				return nil, fmt.Errorf("seed file %q: duplicate path", clean)
			}
			pol := v.policyForLocked(clean)
			data := cloneBytes(f.Data)
			rev0.files[clean] = &fileState{
				path:   clean,
				data:   data,
				sha256: sha256Hex(data),
				policy: pol,
			}
		}
	}
	v.revs = []revision{rev0}
	return v, nil
}

// Rev returns the current workspace revision number (0 for the initial seed).
func (v *VFS) Rev() uint64 {
	v.mu.RLock()
	defer v.mu.RUnlock()
	return uint64(len(v.revs) - 1)
}

// List returns metadata for all files in the current revision, sorted by path.
func (v *VFS) List() []FileInfo {
	v.mu.RLock()
	defer v.mu.RUnlock()

	curRev := uint64(len(v.revs) - 1)
	cur := v.revs[curRev]
	out := make([]FileInfo, 0, len(cur.files))
	for _, fs := range cur.files {
		out = append(out, FileInfo{
			Path:   fs.path,
			Mode:   fs.policy.Mode,
			Lang:   fs.policy.Lang,
			Rev:    curRev,
			Bytes:  len(fs.data),
			SHA256: fs.sha256,
		})
	}
	slices.SortFunc(out, func(a, b FileInfo) int {
		return cmp.Compare(a.Path, b.Path)
	})
	return out
}

// Read returns the full content or a 1-based inclusive line slice [startLine, endLine]
// of the file at path in the current revision.
//
// Pass startLine=0, endLine=0 to read the entire file. Pass endLine=0 with
// startLine>0 to read from startLine through the end of the file. If endLine
// exceeds the total number of lines, it is clamped to the final line.
func (v *VFS) Read(p string, startLine, endLine int) (ReadResult, error) {
	clean, err := cleanVFSPath(p)
	if err != nil {
		return ReadResult{}, fmt.Errorf("read %q: %w", p, err)
	}
	if startLine < 0 || endLine < 0 {
		return ReadResult{}, fmt.Errorf("read %q [%d..%d]: %w", clean, startLine, endLine, ErrInvalidRange)
	}

	v.mu.RLock()
	defer v.mu.RUnlock()

	curRev := uint64(len(v.revs) - 1)
	fs, ok := v.revs[curRev].files[clean]
	if !ok {
		return ReadResult{}, fmt.Errorf("read %q: %w", clean, ErrNotFound)
	}

	lines := splitKeepNL(fs.data)
	total := len(lines)

	res := ReadResult{
		Path:       fs.path,
		Mode:       fs.policy.Mode,
		Lang:       fs.policy.Lang,
		TotalLines: total,
		Rev:        curRev,
		SHA256:     fs.sha256,
	}

	if startLine == 0 && endLine == 0 {
		res.Text = string(fs.data)
		if total > 0 {
			res.StartLine = 1
			res.EndLine = total
		}
		return res, nil
	}

	if total == 0 {
		return ReadResult{}, fmt.Errorf("read %q [%d..%d] of empty file: %w", clean, startLine, endLine, ErrInvalidRange)
	}
	if startLine == 0 {
		startLine = 1
	}
	if endLine == 0 || endLine > total {
		endLine = total
	}
	if startLine > total || startLine > endLine {
		return ReadResult{}, fmt.Errorf("read %q [%d..%d] (total %d): %w", clean, startLine, endLine, total, ErrInvalidRange)
	}

	res.StartLine = startLine
	res.EndLine = endLine
	res.Text = strings.Join(lines[startLine-1:endLine], "")
	return res, nil
}

// EditLines atomically applies non-overlapping 1-based line edits to a
// [ModeWritable] file at path, checking expectedRev (CAS), optional
// ExpectedOld anchors, syntax gate, and policy guards.
func (v *VFS) EditLines(p string, expectedRev uint64, edits []LineEdit, opts EditOptions) (EditResult, error) {
	clean, err := cleanVFSPath(p)
	if err != nil {
		return EditResult{}, fmt.Errorf("edit %q: %w", p, err)
	}

	v.mu.Lock()
	defer v.mu.Unlock()

	fs, curRev, err := v.checkWritableLocked(clean, expectedRev)
	if err != nil {
		return EditResult{Path: clean, OldRev: curRev}, fmt.Errorf("edit %q: %w", clean, err)
	}
	if len(edits) == 0 {
		return EditResult{Path: clean, OldRev: curRev}, fmt.Errorf("edit %q: %w: empty edits", clean, ErrInvalidRange)
	}

	newBytes, err := applyLineEdits(fs.data, edits)
	if err != nil {
		return EditResult{Path: clean, OldRev: curRev}, fmt.Errorf("edit %q: %w", clean, err)
	}
	return v.commitEditLocked(fs, curRev, newBytes, opts)
}

// ApplyBytes replaces the full contents of a [ModeWritable] file at path with
// newBytes, enforcing the same CAS expectedRev, policy, unified diff, syntax
// gate, and guard checks as [VFS.EditLines].
func (v *VFS) ApplyBytes(p string, expectedRev uint64, newBytes []byte, opts EditOptions) (EditResult, error) {
	clean, err := cleanVFSPath(p)
	if err != nil {
		return EditResult{}, fmt.Errorf("apply %q: %w", p, err)
	}

	v.mu.Lock()
	defer v.mu.Unlock()

	fs, curRev, err := v.checkWritableLocked(clean, expectedRev)
	if err != nil {
		return EditResult{Path: clean, OldRev: curRev}, fmt.Errorf("apply %q: %w", clean, err)
	}
	return v.commitEditLocked(fs, curRev, cloneBytes(newBytes), opts)
}

// SetDerived updates or creates a [ModeDerived] file in the current revision
// without requiring CAS or advancing the revision counter. It refuses any path
// whose policy is [ModeReadOnly] or [ModeWritable].
func (v *VFS) SetDerived(p string, data []byte) error {
	clean, err := cleanVFSPath(p)
	if err != nil {
		return fmt.Errorf("set derived %q: %w", p, err)
	}

	v.mu.Lock()
	defer v.mu.Unlock()

	curIdx := len(v.revs) - 1
	cur := v.revs[curIdx]

	var pol Policy
	if existing, ok := cur.files[clean]; ok {
		pol = existing.policy
	} else {
		pol = v.policyForLocked(clean)
	}

	switch pol.Mode {
	case ModeDerived:
		// Allowed.
	case ModeReadOnly:
		return fmt.Errorf("set derived %q: %w (%w)", clean, ErrNotDerived, ErrReadOnly)
	default:
		return fmt.Errorf("set derived %q (mode %s): %w", clean, pol.Mode, ErrNotDerived)
	}

	// Copy-on-write the map of the head revision so earlier revisions remain immutable.
	nextFiles := make(map[string]*fileState, len(cur.files)+1)
	for k, val := range cur.files {
		nextFiles[k] = val
	}
	cloned := cloneBytes(data)
	nextFiles[clean] = &fileState{
		path:   clean,
		data:   cloned,
		sha256: sha256Hex(cloned),
		policy: pol,
	}
	v.revs[curIdx] = revision{files: nextFiles}
	return nil
}

// Diff returns a deterministic unified diff across all files that differ
// between fromRev and toRev.
func (v *VFS) Diff(fromRev, toRev uint64) (string, error) {
	v.mu.RLock()
	defer v.mu.RUnlock()

	maxRev := uint64(len(v.revs) - 1)
	if fromRev > maxRev {
		return "", fmt.Errorf("diff rev %d..%d (max %d): %w", fromRev, toRev, maxRev, ErrInvalidRev)
	}
	if toRev > maxRev {
		return "", fmt.Errorf("diff rev %d..%d (max %d): %w", fromRev, toRev, maxRev, ErrInvalidRev)
	}

	a := v.revs[fromRev].files
	b := v.revs[toRev].files

	pathSet := make(map[string]struct{}, len(a)+len(b))
	for k := range a {
		pathSet[k] = struct{}{}
	}
	for k := range b {
		pathSet[k] = struct{}{}
	}
	paths := make([]string, 0, len(pathSet))
	for k := range pathSet {
		paths = append(paths, k)
	}
	slices.Sort(paths)

	var sb strings.Builder
	for _, p := range paths {
		fa, okA := a[p]
		fb, okB := b[p]
		switch {
		case okA && okB:
			if fa.sha256 == fb.sha256 && bytes.Equal(fa.data, fb.data) {
				continue
			}
			sb.WriteString(UnifiedDiff("a/"+p, "b/"+p, fa.data, fb.data))
		case !okA && okB:
			sb.WriteString(UnifiedDiff("/dev/null", "b/"+p, nil, fb.data))
		case okA && !okB:
			sb.WriteString(UnifiedDiff("a/"+p, "/dev/null", fa.data, nil))
		}
	}
	return sb.String(), nil
}

// Revert appends a new immutable revision whose file states match targetRev
// and returns the new revision number. History is preserved intact.
func (v *VFS) Revert(targetRev uint64) (uint64, error) {
	v.mu.Lock()
	defer v.mu.Unlock()

	maxRev := uint64(len(v.revs) - 1)
	if targetRev > maxRev {
		return 0, fmt.Errorf("revert to rev %d (max %d): %w", targetRev, maxRev, ErrInvalidRev)
	}

	src := v.revs[targetRev].files
	copied := make(map[string]*fileState, len(src))
	for k, fs := range src {
		copied[k] = fs // fileState is immutable
	}
	v.revs = append(v.revs, revision{files: copied})
	return uint64(len(v.revs) - 1), nil
}

// Snapshot emits a complete deterministic [*Archive] of all writable, readonly,
// and derived files at the current revision, plus a freshly generated
// manifest.json entry.
func (v *VFS) Snapshot(headerComment string) *Archive {
	v.mu.RLock()
	defer v.mu.RUnlock()
	return v.snapshotRevLocked(uint64(len(v.revs)-1), headerComment)
}

// SnapshotAt emits a complete deterministic [*Archive] for historical revision
// rev, plus a freshly generated manifest.json entry.
func (v *VFS) SnapshotAt(rev uint64, headerComment string) (*Archive, error) {
	v.mu.RLock()
	defer v.mu.RUnlock()

	maxRev := uint64(len(v.revs) - 1)
	if rev > maxRev {
		return nil, fmt.Errorf("snapshot rev %d (max %d): %w", rev, maxRev, ErrInvalidRev)
	}
	return v.snapshotRevLocked(rev, headerComment), nil
}

func (v *VFS) snapshotRevLocked(rev uint64, headerComment string) *Archive {
	cur := v.revs[rev]
	a := &Archive{
		Comment: cloneBytes([]byte(headerComment)),
		Files:   make([]File, 0, len(cur.files)+1),
	}
	for _, fs := range cur.files {
		if fs.path == "manifest.json" {
			continue
		}
		a.Files = append(a.Files, File{
			Name: fs.path,
			Data: cloneBytes(fs.data),
		})
	}
	a.Sort()

	manifestJSON, err := a.BuildManifest()
	if err == nil {
		a.Files = append(a.Files, File{
			Name: "manifest.json",
			Data: manifestJSON,
		})
		a.Sort()
	}
	return a
}

func (v *VFS) checkWritableLocked(clean string, expectedRev uint64) (*fileState, uint64, error) {
	curRev := uint64(len(v.revs) - 1)
	fs, ok := v.revs[curRev].files[clean]
	if !ok {
		return nil, curRev, ErrNotFound
	}
	switch fs.policy.Mode {
	case ModeWritable:
	case ModeReadOnly:
		return nil, curRev, ErrReadOnly
	case ModeDerived:
		return nil, curRev, ErrDerived
	default:
		return nil, curRev, fmt.Errorf("unsupported mode %q", fs.policy.Mode)
	}
	if expectedRev != curRev {
		return nil, curRev, fmt.Errorf("expected rev %d, current rev %d: %w", expectedRev, curRev, ErrRevMismatch)
	}
	return fs, curRev, nil
}

func (v *VFS) commitEditLocked(fs *fileState, curRev uint64, newBytes []byte, opts EditOptions) (EditResult, error) {
	diff := UnifiedDiff("a/"+fs.path, "b/"+fs.path, fs.data, newBytes)
	res := EditResult{
		Path:        fs.path,
		OldRev:      curRev,
		NewRev:      curRev,
		SHA256:      fs.sha256,
		Bytes:       len(fs.data),
		UnifiedDiff: diff,
	}

	// 1. Run syntax checker according to policy.SyntaxGate.
	checker := opts.SyntaxChecker
	if checker == nil {
		checker = v.syntaxChecker
	}
	if checker != nil && fs.policy.SyntaxGate != GateOff {
		report, err := checker(fs.path, cloneBytes(fs.data), cloneBytes(newBytes))
		if err != nil {
			return res, fmt.Errorf("syntax check %q: %w", fs.path, err)
		}
		res.SyntaxErrors = normalizeFindings(report.Errors, SeverityError)
		res.Warnings = append(res.Warnings, normalizeFindings(report.Warnings, SeverityWarning)...)

		if report.HasErrors() && fs.policy.SyntaxGate == GateStrict && !opts.AllowSyntaxError {
			return res, fmt.Errorf("edit %q: %d syntax error(s): %w", fs.path, len(report.Errors), ErrSyntaxGate)
		}
	}

	// 2. Run policy guards (never bypassed by GateWarn, GateOff, or AllowSyntaxError).
	guards := v.guards
	if opts.Guard != nil {
		guards = append(slices.Clone(guards), opts.Guard)
	}
	for _, g := range guards {
		report, err := g(fs.path, cloneBytes(fs.data), cloneBytes(newBytes))
		if err != nil {
			return res, fmt.Errorf("guard %q: %w", fs.path, err)
		}
		res.Warnings = append(res.Warnings, normalizeFindings(report.Warnings, SeverityWarning)...)
		if report.HasErrors() {
			res.GuardErrors = append(res.GuardErrors, normalizeFindings(report.Errors, SeverityError)...)
		}
	}
	if len(res.GuardErrors) > 0 {
		return res, fmt.Errorf("edit %q: %d guard error(s): %w", fs.path, len(res.GuardErrors), ErrGuardRejected)
	}

	// 3. Commit immutable revision N+1.
	curFiles := v.revs[curRev].files
	nextFiles := make(map[string]*fileState, len(curFiles))
	for k, val := range curFiles {
		nextFiles[k] = val
	}
	newHash := sha256Hex(newBytes)
	nextFiles[fs.path] = &fileState{
		path:   fs.path,
		data:   newBytes,
		sha256: newHash,
		policy: fs.policy,
	}
	v.revs = append(v.revs, revision{files: nextFiles})

	res.NewRev = curRev + 1
	res.SHA256 = newHash
	res.Bytes = len(newBytes)
	return res, nil
}

func (v *VFS) policyForLocked(clean string) Policy {
	if pol, ok := v.exactPolicies[clean]; ok {
		return pol
	}
	for _, rule := range v.patternRules {
		if matchPattern(rule.pattern, clean) {
			pol := rule.policy
			if pol.Lang == "" {
				pol.Lang = inferLang(clean)
			}
			return pol
		}
	}
	return Policy{
		Mode:       ModeReadOnly,
		SyntaxGate: GateStrict,
		Lang:       inferLang(clean),
	}
}

func applyLineEdits(oldData []byte, edits []LineEdit) ([]byte, error) {
	lines := splitKeepNL(oldData)
	total := len(lines)

	sorted := slices.Clone(edits)
	slices.SortStableFunc(sorted, func(a, b LineEdit) int {
		if c := cmp.Compare(a.StartLine, b.StartLine); c != 0 {
			return c
		}
		return cmp.Compare(a.EndLine, b.EndLine)
	})

	// Validate ranges, overlaps, and ExpectedOld anchors atomically before applying.
	for i, e := range sorted {
		if e.StartLine < 1 {
			return nil, fmt.Errorf("edit %d [%d..%d]: %w", i, e.StartLine, e.EndLine, ErrInvalidRange)
		}
		isInsert := e.EndLine == e.StartLine-1
		if isInsert {
			if e.StartLine > total+1 {
				return nil, fmt.Errorf("edit %d insert at line %d (total %d): %w", i, e.StartLine, total, ErrInvalidRange)
			}
			if e.ExpectedOld != "" {
				return nil, fmt.Errorf("edit %d insert at line %d: %w", i, e.StartLine, ErrAnchorMismatch)
			}
		} else {
			if e.EndLine < e.StartLine || e.EndLine > total {
				return nil, fmt.Errorf("edit %d [%d..%d] (total %d): %w", i, e.StartLine, e.EndLine, total, ErrInvalidRange)
			}
			if e.ExpectedOld != "" {
				actual := strings.Join(lines[e.StartLine-1:e.EndLine], "")
				if actual != e.ExpectedOld && strings.TrimSuffix(actual, "\n") != strings.TrimSuffix(e.ExpectedOld, "\n") {
					return nil, fmt.Errorf("edit %d [%d..%d]: %w", i, e.StartLine, e.EndLine, ErrAnchorMismatch)
				}
			}
		}

		if i > 0 {
			prev := sorted[i-1]
			prevIsInsert := prev.EndLine == prev.StartLine-1
			switch {
			case !prevIsInsert && e.StartLine <= prev.EndLine:
				return nil, fmt.Errorf("edits [%d..%d] and [%d..%d]: %w", prev.StartLine, prev.EndLine, e.StartLine, e.EndLine, ErrOverlappingEdits)
			case prevIsInsert && isInsert && prev.StartLine == e.StartLine:
				return nil, fmt.Errorf("duplicate insert at line %d: %w", e.StartLine, ErrOverlappingEdits)
			}
		}
	}

	var buf bytes.Buffer
	cursor := 0 // 0-based index into lines
	for _, e := range sorted {
		startIdx := e.StartLine - 1
		endIdx := e.EndLine // exclusive 0-based end index (equals startIdx for pure insert)
		for cursor < startIdx {
			buf.WriteString(lines[cursor])
			cursor++
		}
		if e.NewText != "" {
			if startIdx == endIdx && startIdx > 0 && startIdx == total && !strings.HasSuffix(lines[total-1], "\n") {
				buf.WriteByte('\n')
			}
			text := e.NewText
			if !strings.HasSuffix(text, "\n") {
				// Preserve newline termination when followed by more lines or
				// when replacing newline-terminated content.
				needNL := endIdx < total
				if !needNL && endIdx > startIdx && strings.HasSuffix(lines[endIdx-1], "\n") {
					needNL = true
				}
				if !needNL && startIdx == endIdx && total > 0 && strings.HasSuffix(lines[total-1], "\n") {
					needNL = true
				}
				if needNL {
					text += "\n"
				}
			}
			buf.WriteString(text)
		}
		cursor = endIdx
	}
	for cursor < total {
		buf.WriteString(lines[cursor])
		cursor++
	}
	return cloneBytes(buf.Bytes()), nil
}

func splitKeepNL(b []byte) []string {
	if len(b) == 0 {
		return nil
	}
	var out []string
	for len(b) > 0 {
		i := bytes.IndexByte(b, '\n')
		if i < 0 {
			out = append(out, string(b))
			break
		}
		out = append(out, string(b[:i+1]))
		b = b[i+1:]
	}
	return out
}

func normalizePolicy(p Policy, filePath string) (Policy, error) {
	if p.Mode == "" {
		p.Mode = ModeReadOnly
	}
	switch p.Mode {
	case ModeWritable, ModeReadOnly, ModeDerived:
	default:
		return Policy{}, fmt.Errorf("unknown mode %q", p.Mode)
	}
	if p.SyntaxGate == "" {
		p.SyntaxGate = GateStrict
	}
	switch p.SyntaxGate {
	case GateStrict, GateWarn, GateOff:
	default:
		return Policy{}, fmt.Errorf("unknown syntax gate %q", p.SyntaxGate)
	}
	if p.Lang == "" && filePath != "" {
		p.Lang = inferLang(filePath)
	}
	return p, nil
}

func normalizeFindings(in []CheckFinding, defaultSev CheckSeverity) []CheckFinding {
	if len(in) == 0 {
		return nil
	}
	out := make([]CheckFinding, len(in))
	for i, f := range in {
		if f.Severity == "" {
			f.Severity = defaultSev
		}
		out[i] = f
	}
	return out
}

func cleanVFSPath(raw string) (string, error) {
	if raw == "" {
		return "", fmt.Errorf("empty path: %w", ErrInvalidPath)
	}
	if strings.ContainsAny(raw, "\x00\r\n") {
		return "", fmt.Errorf("control character in path: %w", ErrInvalidPath)
	}
	if strings.HasPrefix(raw, "/") {
		return "", fmt.Errorf("absolute path: %w", ErrInvalidPath)
	}
	clean := path.Clean(raw)
	if clean == "." || clean == ".." || strings.HasPrefix(clean, "../") {
		return "", fmt.Errorf("path escapes workspace: %w", ErrInvalidPath)
	}
	return clean, nil
}

func isPatternKey(k string) bool {
	return strings.HasSuffix(k, "/") || strings.ContainsAny(k, "*?[")
}

func validatePatternKey(k string) error {
	if k == "" || strings.HasPrefix(k, "/") || strings.ContainsAny(k, "\x00\r\n") {
		return ErrInvalidPath
	}
	if strings.Contains(k, "..") {
		return ErrInvalidPath
	}
	if !strings.HasSuffix(k, "/") {
		if _, err := path.Match(k, "probe"); err != nil {
			return fmt.Errorf("malformed pattern: %w", ErrInvalidPath)
		}
	}
	return nil
}

func matchPattern(pattern, target string) bool {
	if strings.HasSuffix(pattern, "/") {
		return strings.HasPrefix(target, pattern)
	}
	ok, err := path.Match(pattern, target)
	return err == nil && ok
}

func inferLang(p string) string {
	switch strings.ToLower(path.Ext(p)) {
	case ".go":
		return "go"
	case ".cu", ".cuh":
		return "cuda"
	case ".c", ".h":
		return "c"
	case ".cc", ".cpp", ".cxx", ".hpp", ".hh":
		return "cpp"
	case ".ptx":
		return "ptx"
	case ".sass":
		return "sass"
	case ".tileir", ".mlir":
		return "tileir"
	case ".json", ".jsonl":
		return "json"
	case ".diff", ".patch":
		return "diff"
	case ".md":
		return "markdown"
	case ".txt":
		return "text"
	default:
		return ""
	}
}
