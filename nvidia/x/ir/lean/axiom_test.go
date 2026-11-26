package lean

import (
	"errors"
	"os/exec"
	"strings"
	"testing"
)

func TestAxiomAuditRejectsExtraAxiom(t *testing.T) {
	bin, err := exec.LookPath("lean")
	if err != nil {
		t.Skip("Lean unavailable")
	}
	const source = `
namespace LibNvidiaVerify
axiom externalPremise : False
theorem obligation_0 : False := externalPremise
#print axioms obligation_0
end LibNvidiaVerify
`
	_, err = runLeanCheck(t.Context(), bin, source, []string{"obligation_0"})
	if !errors.Is(err, ErrAxiomAudit) || !strings.Contains(err.Error(), "externalPremise") {
		t.Fatalf("got %v, want rejection of the extra axiom", err)
	}
}
