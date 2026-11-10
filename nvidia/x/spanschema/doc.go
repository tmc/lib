// Package spanschema is the registered attribute vocabulary of the spans
// that cudaotlp and its producers export.
//
// The vocabulary has two parts, versioned apart so that adding a serving
// key does not change the version stamped on every profiling export:
//
//   - the core vocabulary: span kinds, kernel roles, and every attribute
//     key outside serve.*, identified by [Version];
//   - the serve.* keys owned by the serving packages, identified by
//     [ServeVersion].
//
// A change to either part needs a new version of that part. [Valid] and
// [IsFloat] answer for both.
//
// The package imports only the standard library, so any producer or
// checker can depend on it.
package spanschema
