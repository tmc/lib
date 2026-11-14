package dcgm

import "fmt"

// A JobID names a job whose statistics the host engine records, as the
// NUL-terminated char[64] that the dcgmJob* functions read.
type JobID [64]byte

// NewJobID returns the JobID for name. The name must be shorter than 64 bytes
// and contain no NUL byte.
func NewJobID(name string) (*JobID, error) {
	var id JobID
	if len(name) >= len(id) {
		return nil, fmt.Errorf("dcgm: job id %q is %d bytes, want at most %d", name, len(name), len(id)-1)
	}
	for i := 0; i < len(name); i++ {
		if name[i] == 0 {
			return nil, fmt.Errorf("dcgm: job id %q contains a NUL byte", name)
		}
	}
	copy(id[:], name)
	return &id, nil
}

// String returns the job name.
func (id *JobID) String() string {
	for i, b := range id {
		if b == 0 {
			return string(id[:i])
		}
	}
	return string(id[:])
}
