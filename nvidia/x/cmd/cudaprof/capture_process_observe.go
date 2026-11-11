package main

import "fmt"

// CLD_EXITED/KILLED/DUMPED are 1/2/3 on the verified Linux/Darwin ABIs.
// Darwin may report a stopped child despite WEXITED (Go issue19314).
func captureExitObservation(want, pid int, code int32) (bool, error) {
	if pid == 0 {
		return false, nil
	}
	if pid != want {
		return false, fmt.Errorf("wait observation returned another child")
	}
	switch code {
	case 1, 2, 3:
		return true, nil
	case 4, 5, 6:
		return false, nil
	}
	return false, fmt.Errorf("unsupported child wait status %d", code)
}
