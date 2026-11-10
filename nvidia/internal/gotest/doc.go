// Package gotest counts the results in go test -json output so that a
// skipped test never reads as a passed one.
//
// [Count] reads the test2json stream of one go test run together with the
// run's exit error. It keeps every test's outcome by name, including the
// output a skipped test printed, and counts as failures the things a plain
// pass/fail tally misses: a package that fails with no failing test (a build
// failure or a panic in TestMain), a test that starts and never finishes (a
// timeout), output that is not test2json, and a nonzero exit with no failure
// event at all. [Report.Err] is nil only if nothing failed and at least one
// test passed.
package gotest
