// Package gate7 reads coverage feedback for a serialized numerical correctness
// calibration. Use a dedicated native process, one instrumented kernel and a
// new output path. With NVBITCOV_FLUSH_PER_LAUNCH=1, read the cumulative
// snapshot after each successful synchronous launch and before issuing another.
// Compare each delta in an interleaved A/B/A fixture sequence against an
// isolated single-launch reference for the matching mode.
//
// The checks validate observable counter behavior. Native timing and the
// behavior of the tool's internal reset still require calibration on device.
package gate7
