//go:build linux && (amd64 || arm64)

package bpfprobe

import (
	"fmt"
	"os"
)

func taskGenerationLayout() (taskLayout, error) { return taskGenerationLayoutWithProcess(false) }

func taskGenerationLayoutWithProcess(process bool) (taskLayout, error) {
	return taskGenerationLayoutOptions(process, false)
}
func taskGenerationLayoutOptions(process, lifecycle bool) (taskLayout, error) {
	data, err := os.ReadFile("/sys/kernel/btf/vmlinux")
	if err != nil {
		return taskLayout{}, fmt.Errorf("bpf probe: kernel btf required: %w", err)
	}
	return decodeTaskLayoutOptions(data, process, lifecycle)
}
