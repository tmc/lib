package traysup

import (
	"errors"
	"fmt"
)

// Kubernetes RBAC subresource names modeled distinctly by traysup.
//
// Access to pods/portforward allows reaching the loopback-bound control API,
// whereas pods/exec allows arbitrary process execution inside the container.
// Callers must verify both subresources explicitly before treating a
// port-forward channel as exec-equivalent.
const (
	SubresourcePodsPortForward = "pods/portforward"
	SubresourcePodsExec        = "pods/exec"
)

// ErrRBACNotExecEquivalent is returned by [VerifyPortForwardExecBoundary] when
// pods/portforward and pods/exec are not both explicitly verified.
var ErrRBACNotExecEquivalent = errors.New("pods/portforward is not exec-equivalent without verified pods/exec")

// RBACCheck records independently verified Kubernetes RBAC permissions for a
// pod's portforward and exec subresources.
type RBACCheck struct {
	Namespace          string `json:"namespace"`
	Pod                string `json:"pod"`
	PortForwardChecked bool   `json:"portforward_checked"`
	PortForwardAllowed bool   `json:"portforward_allowed"`
	ExecChecked        bool   `json:"exec_checked"`
	ExecAllowed        bool   `json:"exec_allowed"`
}

// CanPortForward reports whether pods/portforward was checked and allowed.
func (c RBACCheck) CanPortForward() bool {
	return c.PortForwardChecked && c.PortForwardAllowed
}

// CanExec reports whether pods/exec was checked and allowed.
func (c RBACCheck) CanExec() bool {
	return c.ExecChecked && c.ExecAllowed
}

// EquivalentToExec reports whether both pods/portforward and pods/exec were
// independently checked and allowed.
func (c RBACCheck) EquivalentToExec() bool {
	return c.CanPortForward() && c.CanExec()
}

// VerifyPortForwardExecBoundary verifies that both pods/portforward and
// pods/exec have been checked and allowed before treating port-forward access
// as exec-equivalent.
func VerifyPortForwardExecBoundary(c RBACCheck) error {
	if !c.PortForwardChecked || !c.ExecChecked {
		return fmt.Errorf("%w: must check both %s and %s (checked portforward=%t exec=%t)",
			ErrRBACNotExecEquivalent, SubresourcePodsPortForward, SubresourcePodsExec,
			c.PortForwardChecked, c.ExecChecked)
	}
	if !c.PortForwardAllowed || !c.ExecAllowed {
		return fmt.Errorf("%w: %s=%t %s=%t",
			ErrRBACNotExecEquivalent, SubresourcePodsPortForward, c.PortForwardAllowed,
			SubresourcePodsExec, c.ExecAllowed)
	}
	return nil
}
