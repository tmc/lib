// Command cudalsp runs the pure-Go CUDA Language Server Protocol (LSP 3.17)
// server and offline diagnostic, correlation, and txtar bundle tools.
//
// Supported domains are Go host launch sites, CUDA C/C++ sources and headers,
// Tile IR modules, PTX assemblies, SASS disassemblies/CUBINs, and validated
// cudaprof/advise reports.
//
// Usage:
//
//	cudalsp serve [--stdio | --listen addr] [--root dir] [--profile advise.json] [--bundle-dir dir]
//	cudalsp check [--json] [--profile advise.json] file...
//	cudalsp correlate [--json] [--profile advise.json] file:line[:col] [context-file...]
//	cudalsp bundle --out out.txtar [--header text] [--profile advise.json] file...
//
// # Subcommands
//
// serve starts a JSON-RPC 2.0 LSP 3.17 server over stdio (default), a loopback
// TCP address (tcp:127.0.0.1:8714, tcp:[::1]:port, or tcp:localhost:port), or
// a Unix domain socket (unix:/path/to.sock). Non-loopback TCP listen addresses
// are refused so remote GPU workflows forward explicitly over SSH. When --root
// is given, supported files in that directory tree are preloaded into the
// workspace. When --bundle-dir is given, cudalsp/exportBundle requests write
// deterministic txtar archives inside that directory.
//
// check loads the given files into the analysis engine, prints diagnostics
// across all supported domains, and exits with status 1 if any error-severity
// diagnostic is reported.
//
// correlate maps a 1-based file:line[:col] coordinate across workspace layers
// using only explicit provenance (content SHA-256 digests, compilation links,
// lineinfo, and validated cudaprof/advise evidence). Unlinked layers are
// reported explicitly as unresolved rather than joined by symbol name alone.
//
// bundle analyzes the given files and writes a deterministic txtar archive
// containing each input file, diagnostics/lsp_diagnostics.json, manifest.json
// with per-file SHA-256 digests, and an optional profile/cudaprof_advise.json.
//
// # Exit Codes
//
//	0  success (no error-severity diagnostics)
//	1  check found one or more error-severity diagnostics
//	2  invalid flags, missing files, profile validation failure, or I/O error
package main
