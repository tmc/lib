package main

import _ "embed"

// defaultOps is the -ops value that names the built-in rules in
// defaultops.txt instead of a file.
const defaultOps = "default"

//go:embed defaultops.txt
var defaultOpsText string

//go:embed ops_default.txt
var defaultDeltaOpsText string

// ds4Ops is the -ops value that names the built-in delta rules for the ds4 C
// engine in ops_ds4.txt.
const ds4Ops = "ds4"

//go:embed ops_ds4.txt
var ds4DeltaOpsText string
