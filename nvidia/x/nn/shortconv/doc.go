// Package shortconv implements static causal depthwise convolution over BF16
// input rows on the host. A kernel contains immutable taps. Each independent
// sequence has its own state, which stores a fixed number of recent inputs.
//
// Taps are channel-major, with the oldest input first and the current input
// last. Inputs and history are row-major. State starts with zero padding
// unless initialized with preceding inputs.
package shortconv
