package cudaptx

import (
	"fmt"
	"strings"
)

// MergeOptions configures whole-program PTX splicing in [MergeModules].
type MergeOptions struct {
	// DropExternFuncs lists external device function names whose ".extern .func"
	// forward declarations in primaryPTX should be removed when splicing libraryPTX.
	// In addition, any function defined in libraryPTX is automatically dropped from
	// ".extern .func" declarations in primaryPTX.
	DropExternFuncs []string

	// DropExternGlobals lists global symbol names whose ".extern .global" or
	// placeholder ".global" declarations in primaryPTX should be removed because
	// libraryPTX provides the authoritative definition.
	DropExternGlobals []string
}

// MergeModules splices the device functions and globals of libraryPTX into
// primaryPTX to produce a single whole-program PTX module that compiles without
// relocatable device code (-rdc).
//
// Both primaryPTX and libraryPTX are validated with [Parse], and the resulting
// merged PTX is re-validated with [Parse] before returning.
func MergeModules(primaryPTX, libraryPTX string, opts MergeOptions) (string, error) {
	primMod, err := validateMergeModule("primary", primaryPTX)
	if err != nil {
		return "", err
	}
	libMod, err := validateMergeModule("library", libraryPTX)
	if err != nil {
		return "", err
	}

	primArch, _ := targetArchitecture(primMod.Target)
	libArch, _ := targetArchitecture(libMod.Target)
	if !architectureCompatible(primArch, libArch) {
		return "", fmt.Errorf("cudaptx: merge modules: library .target %s is newer than or incompatible with primary .target %s", libMod.Target, primMod.Target)
	}
	if primMod.AddressSize != 0 && libMod.AddressSize != 0 && primMod.AddressSize != libMod.AddressSize {
		return "", fmt.Errorf("cudaptx: merge modules: address size mismatch: primary has %d, library has %d", primMod.AddressSize, libMod.AddressSize)
	}

	primVer, _ := parseISAVersion(primMod.Version)
	libVer, _ := parseISAVersion(libMod.Version)
	mergedVersion := primMod.Version
	if primVer.less(libVer) {
		mergedVersion = libMod.Version
	}

	dropFuncs := make(map[string]bool, len(opts.DropExternFuncs)+len(libMod.Kernels))
	for _, name := range opts.DropExternFuncs {
		if name = strings.TrimSpace(name); name != "" {
			dropFuncs[name] = true
		}
	}
	var libDefinedFuncs []string
	for _, k := range libMod.Kernels {
		if k.Body && !k.Entry && k.Name != "" {
			dropFuncs[k.Name] = true
			libDefinedFuncs = append(libDefinedFuncs, k.Name)
		}
	}

	var primEntryNames []string
	for _, k := range primMod.Kernels {
		if k.Entry && k.Name != "" {
			primEntryNames = append(primEntryNames, k.Name)
		}
	}

	dropGlobals := make(map[string]bool, len(opts.DropExternGlobals))
	for _, name := range opts.DropExternGlobals {
		if name = strings.TrimSpace(name); name != "" {
			dropGlobals[name] = true
		}
	}

	libBody := extractLibraryBody(libraryPTX)
	merged := splicePrimaryAndLibrary(primaryPTX, libBody, mergedVersion, dropFuncs, dropGlobals)

	mergedMod, err := Parse(strings.NewReader(merged))
	if err != nil {
		return "", fmt.Errorf("cudaptx: merge modules: validate merged PTX: %w", err)
	}
	for _, fn := range libDefinedFuncs {
		if k := mergedMod.Kernel(fn); k == nil || !k.Body {
			return "", fmt.Errorf("cudaptx: merge modules: merged PTX missing library function %q", fn)
		}
	}
	for _, entry := range primEntryNames {
		if k := mergedMod.Kernel(entry); k == nil || !k.Entry {
			return "", fmt.Errorf("cudaptx: merge modules: merged PTX missing primary kernel %q", entry)
		}
	}

	return merged, nil
}

func validateMergeModule(role, src string) (*Module, error) {
	if strings.TrimSpace(src) == "" {
		return nil, fmt.Errorf("cudaptx: merge %s module: empty PTX input", role)
	}
	m, err := Parse(strings.NewReader(src))
	if err != nil {
		return nil, fmt.Errorf("cudaptx: merge %s module: %w", role, err)
	}
	if m.Version == "" {
		return nil, fmt.Errorf("cudaptx: merge %s module: module has no .version directive", role)
	}
	if _, err := parseISAVersion(m.Version); err != nil {
		return nil, fmt.Errorf("cudaptx: merge %s module .version: %w", role, err)
	}
	if m.Target == "" {
		return nil, fmt.Errorf("cudaptx: merge %s module: module has no .target directive", role)
	}
	if arch, ok := targetArchitecture(m.Target); !ok {
		return nil, fmt.Errorf("cudaptx: merge %s module .target %q: malformed architecture %q", role, m.Target, arch)
	}
	if err := validateModuleStructure(src); err != nil {
		return nil, fmt.Errorf("cudaptx: merge %s module: %w", role, err)
	}
	return m, nil
}

// validateModuleStructure rejects unclosed block comments, string literals, or
// brace blocks that the streaming statement scanner in Parse tolerates.
func validateModuleStructure(src string) error {
	var (
		inBlockComment bool
		inString       bool
		inSection      bool
		sectionDepth   int
		sectionOpened  bool
		inSectionSrc   bool
		braceDepth     int
	)
	lines := strings.Split(src, "\n")
	for _, rawLine := range lines {
		if inSection {
			t := strings.TrimSpace(rawLine)
			switch {
			case inSectionSrc:
				if t == ".source_end" {
					inSectionSrc = false
				}
			case t == ".source_begin":
				inSectionSrc = true
			default:
				if strings.Contains(t, "{") {
					sectionOpened = true
				}
				sectionDepth += strings.Count(t, "{") - strings.Count(t, "}")
				if sectionOpened && sectionDepth <= 0 {
					inSection = false
				}
			}
			continue
		}
		if !inString && !inBlockComment && strings.HasPrefix(strings.TrimSpace(rawLine), ".nv_intermediate_source_section") {
			inSection = true
			sectionDepth = strings.Count(rawLine, "{") - strings.Count(rawLine, "}")
			sectionOpened = sectionDepth > 0
			continue
		}
		line, stillInBlock := stripComments(rawLine, inBlockComment, inString)
		inBlockComment = stillInBlock
		for i := 0; i < len(line); i++ {
			if inString {
				switch line[i] {
				case '\\':
					if i+1 < len(line) {
						i++
					}
				case '"':
					inString = false
				}
				continue
			}
			switch line[i] {
			case '"':
				inString = true
			case '{':
				braceDepth++
			case '}':
				braceDepth--
				if braceDepth < 0 {
					return fmt.Errorf("unmatched closing brace '}'")
				}
			}
		}
	}
	if inBlockComment {
		return fmt.Errorf("unterminated block comment")
	}
	if inString {
		return fmt.Errorf("unterminated string literal")
	}
	if braceDepth != 0 {
		return fmt.Errorf("unclosed brace block (depth %d)", braceDepth)
	}
	return nil
}

var moduleHeaderDirectives = []string{".version", ".target", ".address_size"}

// extractLibraryBody strips module-level header directives (.version, .target,
// .address_size) and file-table declarations (.file) from libraryPTX, returning
// the remaining body lines.
func extractLibraryBody(libraryPTX string) string {
	lines := strings.Split(libraryPTX, "\n")
	var (
		out            []string
		inBlockComment bool
		inString       bool
	)
	for _, rawLine := range lines {
		clean, stillInBlock := stripComments(rawLine, inBlockComment, inString)
		inBlockComment = stillInBlock
		trimmed := strings.TrimSpace(clean)
		if !inString {
			if _, ok := hasAnyPrefix(trimmed, moduleHeaderDirectives); ok {
				updateStringState(clean, &inString)
				continue
			}
			if _, ok := hasAnyPrefix(trimmed, []string{".file"}); ok {
				updateStringState(clean, &inString)
				continue
			}
		}
		updateStringState(clean, &inString)
		// Rewrite any .loc directives from the library into comments so they do
		// not collide with the primary module's .file numbering table.
		if !inString {
			if _, ok := hasAnyPrefix(trimmed, []string{".loc", ".loc_intermediate"}); ok {
				continue
			}
		}
		out = append(out, rawLine)
	}
	return strings.TrimSpace(strings.Join(out, "\n"))
}

func updateStringState(clean string, inString *bool) {
	for i := 0; i < len(clean); i++ {
		if *inString {
			if clean[i] == '\\' && i+1 < len(clean) {
				i++
				continue
			}
			if clean[i] == '"' {
				*inString = false
			}
			continue
		}
		if clean[i] == '"' {
			*inString = true
		}
	}
}

// splicePrimaryAndLibrary rewrites primaryPTX by upgrading .version to
// mergedVersion, inserting libBody immediately after the module header block
// (.version / .target / .address_size), and dropping matching .extern .func and
// global declarations.
func splicePrimaryAndLibrary(primaryPTX, libBody, mergedVersion string, dropFuncs, dropGlobals map[string]bool) string {
	lines := strings.Split(primaryPTX, "\n")

	// Find the last module header directive line (.version, .target, .address_size)
	// before the first function, kernel, or global declaration.
	headerEndIdx := -1
	var (
		inBlockComment bool
		inString       bool
	)
	for i, rawLine := range lines {
		clean, stillInBlock := stripComments(rawLine, inBlockComment, inString)
		inBlockComment = stillInBlock
		trimmed := strings.TrimSpace(clean)
		if !inString && trimmed != "" {
			if dir, ok := hasAnyPrefix(trimmed, moduleHeaderDirectives); ok {
				headerEndIdx = i
				if dir == ".version" && mergedVersion != "" {
					lines[i] = ".version " + mergedVersion
				}
			} else if isFunctionHeader(trimmed) || isGlobalDirective(trimmed) {
				updateStringState(clean, &inString)
				break
			}
		}
		updateStringState(clean, &inString)
	}

	var out []string
	inBlockComment = false
	inString = false
	spliced := false

	for i := 0; i < len(lines); i++ {
		rawLine := lines[i]
		clean, stillInBlock := stripComments(rawLine, inBlockComment, inString)
		inBlockComment = stillInBlock
		trimmed := strings.TrimSpace(clean)

		// Check for multi-line or single-line .extern .func or global declaration to drop.
		if !inString && trimmed != "" {
			if endIdx, stmtClean, ok := collectTopLevelDeclaration(lines, i, inBlockComment); ok {
				if shouldDropFuncDecl(stmtClean, dropFuncs) || shouldDropGlobalDecl(stmtClean, dropGlobals) {
					// Advance comment/string state across the skipped lines.
					for j := i + 1; j <= endIdx; j++ {
						c, sb := stripComments(lines[j], inBlockComment, inString)
						inBlockComment = sb
						updateStringState(c, &inString)
					}
					i = endIdx
					continue
				}
			}
		}

		updateStringState(clean, &inString)
		out = append(out, rawLine)

		if !spliced && i == headerEndIdx {
			spliced = true
			if libBody != "" {
				out = append(out, "", libBody, "")
			}
		}
	}

	if !spliced && libBody != "" {
		out = append([]string{libBody}, out...)
	}

	return strings.Join(out, "\n")
}

// collectTopLevelDeclaration checks if line startIdx begins a top-level
// ".extern .func" or ".global"/".extern .global" declaration and scans forward
// until its terminating ";" (or returns false if it opens a function body "{{").
func collectTopLevelDeclaration(lines []string, startIdx int, inBlockAfterFirst bool) (endIdx int, combined string, ok bool) {
	firstClean, _ := stripComments(lines[startIdx], false, false)
	firstTrim := strings.TrimSpace(firstClean)
	if !isExternFuncPrefix(firstTrim) && !isGlobalDirective(firstTrim) {
		return startIdx, "", false
	}

	var (
		parts       []string
		inBlock     bool
		inStr       bool
		braceDepth  int
		isFuncStart = isExternFuncPrefix(firstTrim)
	)
	for i := startIdx; i < len(lines); i++ {
		c, sb := stripComments(lines[i], inBlock, inStr)
		inBlock = sb
		t := strings.TrimSpace(c)
		if t != "" {
			parts = append(parts, t)
		}
		for j := 0; j < len(c); j++ {
			if inStr {
				if c[j] == '\\' && j+1 < len(c) {
					j++
					continue
				}
				if c[j] == '"' {
					inStr = false
				}
				continue
			}
			switch c[j] {
			case '"':
				inStr = true
			case '{':
				if isFuncStart {
					// A function with a body is a definition, not an .extern forward declaration.
					return startIdx, "", false
				}
				braceDepth++
			case '}':
				if braceDepth > 0 {
					braceDepth--
				}
			case ';':
				if braceDepth == 0 {
					return i, strings.Join(parts, " "), true
				}
			}
		}
	}
	return startIdx, "", false
}

func isExternFuncPrefix(s string) bool {
	fields := strings.Fields(s)
	if len(fields) < 2 {
		return false
	}
	hasExtern := false
	for _, f := range fields {
		switch f {
		case ".extern":
			hasExtern = true
		case ".visible", ".weak", ".common":
			continue
		case ".func":
			return hasExtern
		default:
			return false
		}
	}
	return false
}

func isGlobalDirective(s string) bool {
	fields := strings.Fields(s)
	for _, f := range fields {
		switch f {
		case ".extern", ".visible", ".weak", ".common":
			continue
		case ".global":
			return true
		default:
			return false
		}
	}
	return false
}

func shouldDropFuncDecl(stmt string, dropFuncs map[string]bool) bool {
	if len(dropFuncs) == 0 || !isExternFuncPrefix(stmt) {
		return false
	}
	k := parseFunctionHeader(stmt, 1)
	if k == nil || k.Body || k.Entry {
		return false
	}
	return dropFuncs[k.Name]
}

func shouldDropGlobalDecl(stmt string, dropGlobals map[string]bool) bool {
	if len(dropGlobals) == 0 || !isGlobalDirective(stmt) {
		return false
	}
	name := parseGlobalSymbolName(stmt)
	return name != "" && dropGlobals[name]
}

// parseGlobalSymbolName extracts the identifier from a PTX .global declaration
// such as:
//
//	.extern .global .align 4 .b8 I_VideoBuffer[];
//	.visible .global .align 4 .u32 colors[256] = {0, 1};
//	.global .u64 screen_ptr;
func parseGlobalSymbolName(stmt string) string {
	stmt = strings.TrimSpace(strings.TrimSuffix(strings.TrimSpace(stmt), ";"))
	if eq := strings.Index(stmt, "="); eq >= 0 {
		stmt = strings.TrimSpace(stmt[:eq])
	}
	fields := strings.Fields(stmt)
	for i := 0; i < len(fields); i++ {
		f := fields[i]
		if f == ".align" {
			i++ // skip alignment byte count
			continue
		}
		if strings.HasPrefix(f, ".") {
			continue
		}
		if b := strings.Index(f, "["); b >= 0 {
			f = f[:b]
		}
		return strings.TrimSpace(f)
	}
	return ""
}
