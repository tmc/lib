// Package cudainject contains the source assets used by the injection agent.
package cudainject

import "embed"

// Sources contains the unchanged inputs compiled by native/build_agent.sh:
// cupti_agent.c and every file it includes by a quoted name.
//
//go:embed native/cupti_agent.c native/api_referenced.h native/cupti_memory.h native/cupti_dependency.h native/cupti_metrics.h native/cupti_plan.h
var Sources embed.FS
