//go:build race

package servestrategy

// raceEnabled reports a -race build. The two whole-search tests run in
// one goroutine, so the race detector checks nothing in them and only
// multiplies their minute of CPU; they skip under it.
const raceEnabled = true
