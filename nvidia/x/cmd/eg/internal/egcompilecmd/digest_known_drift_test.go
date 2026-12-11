package egcompilecmd

import (
	"fmt"
	"testing"
)

type legacyDigestMismatch struct {
	have string
	want string
}

// knownLegacyDigestDrift tracks any temporary host-gate exemptions for legacy
// digest drift. It is empty after refreshing testdata/digests.txt.
var knownLegacyDigestDrift = map[string]legacyDigestMismatch{}

func checkLegacyDigest(got, want string, err error, known legacyDigestMismatch, listed bool) error {
	if err != nil {
		return err
	}
	if listed {
		if got != known.have || want != known.want {
			return fmt.Errorf("known drift changed: have %q, want %q; baseline have %q, want %q", got, want, known.have, known.want)
		}
		return nil
	}
	if !resultMatches(want, got) {
		return fmt.Errorf("unexpected output: have %q, want %q", got, want)
	}
	return nil
}

func TestOutputDigestsKnownDriftGuard(t *testing.T) {
	known := legacyDigestMismatch{have: "sha256:historical", want: "sha256:golden"}
	for _, tt := range []struct {
		name   string
		got    string
		want   string
		runErr error
		listed bool
		ok     bool
	}{
		{name: "exact legacy drift", got: known.have, want: known.want, listed: true, ok: true},
		{name: "ordinary match", got: known.want, want: known.want, ok: true},
		{name: "reviewed refusal substring", got: "refused: compiler: unsupported mode", want: "refused: unsupported mode", ok: true},
		{name: "changed output", got: "sha256:mutant", want: known.want, listed: true},
		{name: "changed golden", got: known.have, want: "sha256:mutant", listed: true},
		{name: "drift resolved", got: known.want, want: known.want, listed: true},
		{name: "additional mismatch", got: known.have, want: known.want},
		{name: "listed execution failure", got: known.have, want: known.want, listed: true, runErr: fmt.Errorf("non-deterministic output")},
		{name: "ordinary execution failure", got: known.want, want: known.want, runErr: fmt.Errorf("unexpected execution error")},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if err := checkLegacyDigest(tt.got, tt.want, tt.runErr, known, tt.listed); (err == nil) != tt.ok {
				t.Fatalf("checkLegacyDigest = %v, want success %v", err, tt.ok)
			}
		})
	}
}
