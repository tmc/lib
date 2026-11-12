// Package testdeadline bounds a test's subprocess and device waits by the
// test binary's own deadline instead of a fixed timeout.
//
// A fixed timeout of a few seconds around a compile or an exec fails on a
// loaded host, and fails as "signal: killed" rather than as a timeout.
// [Context] ends shortly before go test -timeout would panic, so a slow wait
// gets all the time the run allows and a hung one is still reported by the
// test. [Command] runs a subprocess under that context and stops waiting
// for its children's output soon after the context is done. [Err] makes an
// error caused by that deadline say it timed out.
//
//	ctx := testdeadline.Context(t)
//	out, err := testdeadline.Command(ctx, nvcc, "-o", bin, src).CombinedOutput()
//	if err != nil {
//		t.Fatalf("nvcc: %v\n%s", testdeadline.Err(ctx, err), out)
//	}
package testdeadline
