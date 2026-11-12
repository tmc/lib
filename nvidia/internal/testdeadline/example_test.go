package testdeadline_test

import (
	"context"
	"errors"
	"fmt"
	"os/exec"
	"time"

	"github.com/tmc/lib/nvidia/internal/testdeadline"
)

func ExampleErr() {
	ctx, cancel := context.WithDeadlineCause(context.Background(), time.Now(), errors.New("timed out before the go test deadline"))
	defer cancel()
	err := exec.CommandContext(ctx, "sleep", "1").Run()
	fmt.Println(testdeadline.Err(ctx, err))
	// Output:
	// timed out before the go test deadline: context deadline exceeded
}

func ExampleCommand() {
	ctx, cancel := context.WithDeadlineCause(context.Background(), time.Now(), errors.New("timed out before the go test deadline"))
	defer cancel()
	_, err := testdeadline.Command(ctx, "sh", "-c", "sleep 30; echo done").CombinedOutput()
	fmt.Println(testdeadline.Err(ctx, err))
	// Output:
	// timed out before the go test deadline: context deadline exceeded
}
