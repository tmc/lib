//go:build !native

package checkpoint

// nativeBuild reports whether the test binary was compiled with the native
// build tag.
const nativeBuild = false
