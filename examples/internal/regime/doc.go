// Package regime classifies serving load into named regimes and decides
// when a server should switch between the plans extracted for them.
//
// A [Window] turns finished requests into [Features]: arrival rate and mean
// prompt and output lengths over a sliding time span. A [Classifier] maps
// features to the first [Regime] whose ranges contain them, or reports that
// they lie outside every regime (outside the calibrated hull) and names the
// nearest one.
//
// A [Controller] applies a dwell time: a new classification takes effect
// only after it has held for the dwell, so a load that oscillates faster
// than the dwell causes no switches, and in any span of length T there are
// at most T/dwell switches. While the current regime still contains the
// features it is kept, even where regimes overlap.
//
// Features that stay outside the hull for the dwell trigger one background
// re-extraction. Until its result is admitted the controller runs the
// nearest in-hull regime and counts each such observation as a fallback;
// a refused result leaves it there until the load returns to the hull.
//
// Regimes come from recorded load: [FromProfile] reads one from the
// [github.com/tmc/lib/nvidia/x/loadprofile.Profile] of a server's step
// log, and a [Calibration] holds such regimes with their provenance and
// the thresholds no recording supplies, which are owed rather than
// guessed.
//
// Times are supplied by the caller, so a test can drive a controller with a
// fake clock.
package regime
