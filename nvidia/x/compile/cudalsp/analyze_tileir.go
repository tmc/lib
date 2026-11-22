package cudalsp

import (
	"fmt"
	"regexp"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

var tileShape = regexp.MustCompile(`\btile<((?:[0-9]+x)+)`)

func tileIRSyntaxDiagnostics(doc *Document, mod *tileir.Module) []Diagnostic {
	var diags []Diagnostic
	add := func(line int, code, message string) {
		diags = append(diags, Diagnostic{
			Range: lineRange(doc.Text, line), Severity: SeverityError,
			Code: code, Source: "cudalsp/tileir", Message: message,
		})
	}
	for _, op := range mod.AllOperations() {
		if strings.HasPrefix(op.OpCode, "cuda_tile.") && tileir.LookupDoc(op.OpCode) == nil {
			add(op.Line-1, "tileir.unknown_op", fmt.Sprintf("unknown Tile IR operation %q", op.OpCode))
		}
	}
	for i, line := range strings.Split(doc.Text, "\n") {
		code, _, _ := strings.Cut(line, "//")
		for _, m := range tileShape.FindAllStringSubmatch(code, -1) {
			for _, dim := range strings.Split(strings.TrimSuffix(m[1], "x"), "x") {
				n, err := strconv.ParseUint(dim, 10, 64)
				if err != nil || n == 0 || n&(n-1) != 0 {
					add(i, "tileir.shape", fmt.Sprintf("tile dimension %s must be a power of two", dim))
				}
			}
		}
	}
	return diags
}

func analyzeTileIRDoc(doc *Document) {
	mod, err := tileir.ParseString(doc.Text)
	if err != nil {
		line := max(0, extractLineNumber(err.Error(), 1)-1)
		doc.Diagnostics = append(doc.Diagnostics, Diagnostic{
			Range:    Range{Start: Position{Line: line, Character: 0}, End: Position{Line: line, Character: 1}},
			Severity: SeverityError,
			Code:     "tileir.parse",
			Source:   "cudalsp/tileir",
			Message:  err.Error(),
		})
		return
	}
	doc.tileirData = &tileirDocAnalysis{Module: mod}
	doc.Diagnostics = append(doc.Diagnostics, tileIRSyntaxDiagnostics(doc, mod)...)

	hazards, shapeErrs := mod.Verify()
	for _, h := range hazards {
		line := 0
		if h.Op != nil && h.Op.Line > 0 {
			line = h.Op.Line - 1
		}
		doc.Diagnostics = append(doc.Diagnostics, Diagnostic{
			Range:    lineRange(doc.Text, line),
			Severity: SeverityError,
			Code:     "tileir.token." + h.Kind.String(),
			Source:   "cudalsp/tileir",
			Message:  h.String(),
		})
	}
	for _, se := range shapeErrs {
		line := 0
		if se.Op != nil && se.Op.Line > 0 {
			line = se.Op.Line - 1
		}
		doc.Diagnostics = append(doc.Diagnostics, Diagnostic{
			Range:    lineRange(doc.Text, line),
			Severity: SeverityError,
			Code:     "tileir.shape",
			Source:   "cudalsp/tileir",
			Message:  se.String(),
		})
	}

	// Audit for scalar memory fallback hazards and attached compiler remarks.
	for _, fn := range mod.Functions {
		for _, op := range fn.AllOperations() {
			line := max(0, op.Line-1)
			clean := strings.TrimPrefix(strings.ToLower(op.OpCode), "cuda_tile.")
			for _, forbid := range tileir.ForbidScalarMemoryFallbacks {
				forbidClean := strings.TrimPrefix(strings.ToLower(forbid), "cuda_tile.")
				if clean == forbidClean {
					doc.Diagnostics = append(doc.Diagnostics, Diagnostic{
						Range:    lineRange(doc.Text, line),
						Severity: SeverityWarning,
						Code:     "tileir.audit.scalar_fallback",
						Source:   "cudalsp/tileir",
						Message:  fmt.Sprintf("scalar memory fallback opcode %q bypasses TMA bulk view pipeline", op.OpCode),
					})
				}
			}
			for _, r := range op.Remarks {
				sev := SeverityInformation
				if strings.EqualFold(r.Kind, "missed") || strings.EqualFold(r.Kind, "failed") || strings.EqualFold(r.Kind, "warning") {
					sev = SeverityWarning
				}
				msg := r.Remark
				if msg == "" {
					msg = r.Reason
				}
				if msg == "" {
					msg = r.Name
				}
				doc.Diagnostics = append(doc.Diagnostics, Diagnostic{
					Range:    lineRange(doc.Text, line),
					Severity: sev,
					Code:     "tileir.remark",
					Source:   "cudalsp/tileir",
					Message:  fmt.Sprintf("%s: %s", r.Pass, msg),
				})
			}
		}
	}
}
