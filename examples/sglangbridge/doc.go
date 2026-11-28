// Package sglangbridge defines typed manifests and parity verification for
// single-op SGLang overrides. Its embedded Python shim runs a host mock.
//
// [MarshalManifest] and [ParseManifest] serialize and validate JSON manifests
// shared with the shim. [WriteShim] writes it into a target directory.
// [CheckParity] and [VerifyParityReceipt] compare stock and override outputs
// using maximum absolute error, RMSE, and finiteness checks.
package sglangbridge
