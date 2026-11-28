package egcompilecmd

import (
	"fmt"
	"testing"
)

type legacyDigestMismatch struct {
	have string
	want string
}

// The five legacy mismatches introduced at 182fd04401 were reproduced at
// 2f6d7c9d1b and bf60026a3b. Only the NVIDIA host gate accepts this exact set.
var knownLegacyDigestDrift = map[string]legacyDigestMismatch{
	"llama-3.2-1b-instruct.facts.json -format json -device NVIDIA H200": {
		have: "sha256:40756655b3d4022012b279863a7da8be010384c5798ce7380bff3c318cdb3421",
		want: "sha256:1e9766a4b9f33dbf2bf86d930a5f633005ba2476e00aedc8d57605c2668c6743",
	},
	"llama-3.2-1b-instruct.facts.json -format cuda -beam 2 -device NVIDIA H200": {
		have: "sha256:bf42efbe1688b756e5677b56ce782447fa3598d38bc79b109907d35ace2cab80",
		want: "sha256:154a0877ecf3c13c1353b4077a4004912c0b0de27d5f9da97c383005b84bce87",
	},
	"llama-3.2-1b-instruct.facts.json -format cuda -beam 1 -cross-layer -m 1,2,3,4,5,6,7,8,9 -seq 256 -device NVIDIA H200": {
		have: "sha256:21fd536882533d36a1fb00642fcde430db22d85134cf296dfc2ce83b33cf0c90",
		want: "sha256:589d5a42093d382956964ad32e4bf91744c5878ef45605966988f39f663fc9db",
	},
	"llama-3.2-1b-instruct.facts.json -format json -m 1,64 -beam 2 -cross-layer -device NVIDIA H200": {
		have: "sha256:4350b0a19701c158097bfe5d1e63761574eace3e4841a5173f769f77a47156b7",
		want: "sha256:28d986be708f01100d5cf8c5343ea12e7d1aaa939614aaf08da8b097bd4231e8",
	},
	"moe-sigmoid.facts.json -format json -device NVIDIA GB10 -m 2,64 -seq 512": {
		have: "sha256:3787497725889b5e0a579a483729670d105cfe62ef9e1fe9119fa32f8a10ad08",
		want: "sha256:bf6475a0949ba76c155496765d7fa4c34342252b8b88abd62388bce376cbdc9b",
	},
}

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
