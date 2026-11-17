//go:build !darwin && !linux

package lock

// groupAlive cannot inspect process groups on this platform and reports a
// recorded group as alive, so its owner is never reclaimed.
func groupAlive(pgid int) bool {
	return true
}
