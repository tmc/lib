package lower

import "github.com/tmc/lib/nvidia/x/tile/mega"

// IKETScopeEvent is the IKET event ID recorded by [AddIKETScope].
const IKETScopeEvent = mega.IKETScopeEvent

// IKETScope configures per-kernel IKET CTA timing.
type IKETScope = mega.IKETScope

// IKETScopePrelude forwards to [mega.IKETScopePrelude].
func IKETScopePrelude(slots int) string {
	return mega.IKETScopePrelude(slots)
}

// AddIKETScope forwards to [mega.AddIKETScope].
func AddIKETScope(src string, scopes map[string]IKETScope) (string, []string, error) {
	return mega.AddIKETScope(src, scopes)
}
