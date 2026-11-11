// Package testdeadline bounds a test's subprocess and device waits by the
// test binary's own deadline instead of a fixed timeout.
//
// A fixed timeout of a few seconds around a compile or an exec fails on a
// loaded host, and fails as "signal: killed" rather than as a timeout.
// [Context] ends shortly before go test -timeout would panic, so a slow wait
// gets all the time the run allows and a hung one is still reported by the
// test. [Err] makes an error caused by that deadline say it timed out.
//
//	ctx := testdeadline.Context(t)
//	out, err := exec.CommandContext(ctx, bin).CombinedOutput()
//	if err != nil {
//		t.Fatalf("run %s: %v\n%s", bin, testdeadline.Err(ctx, err), out)
//	}
package testdeadline
