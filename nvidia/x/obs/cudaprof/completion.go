package cudaprof

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"strings"
)

// CompletionMarkerEnv carries the capture-issued device-completion challenge.
const CompletionMarkerEnv = "CUDAPROF_COMPLETION_MARKER"

// CompletionMarker returns the synchronization marker bound to the capture
// session and the lowercase SHA-256 digest of the workload executable.
func CompletionMarker(session, binary string) string {
	b, err := hex.DecodeString(binary)
	if session == "" || err != nil || len(b) != sha256.Size || binary != strings.ToLower(binary) {
		return ""
	}
	token := sha256.Sum256([]byte("cudaprof-device-completion/v1\x00" + session + "\x00" + binary))
	return fmt.Sprintf("cudaprof:device-complete:%x", token)
}
