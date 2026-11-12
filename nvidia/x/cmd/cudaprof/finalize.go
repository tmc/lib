package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"time"
)

const finalizeUsage = `usage: cudaprof finalize [-timeout 30s] [-json] PATH

Finalize a running capture that was started with

	cudaprof capture --finalize-request=PATH ... -- command

Every process of that capture flushes CUPTI and closes its journal, and keeps
running. Finalize creates PATH, waits for the controller's receipt at
PATH.done, and prints it. It exits 0 when every process still running was
finalized, and 2 when one was not or no controller answered in time.

Run it before a framework that ends its workers with SIGKILL shuts down: a
kill after the receipt loses nothing, and a kill before it loses whatever
CUPTI still held. Sending the controller SIGUSR1 raises the same request.

Collection is over once the request is raised. See cudaprof help capture.
`

// runFinalizeCommand raises a capture's finalize request and waits for the
// controller's receipt.
func runFinalizeCommand(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("finalize", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	timeout := fs.Duration("timeout", 30*time.Second, "how long to wait for the receipt")
	asJSON := fs.Bool("json", false, "print the receipt as JSON")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			_, err = fmt.Fprint(stdout, finalizeUsage)
			return err
		}
		return fmt.Errorf("finalize: %w", err)
	}
	if fs.NArg() != 1 {
		return errors.New(finalizeUsage)
	}
	receipt, err := requestFinalize(fs.Arg(0), *timeout)
	if err != nil {
		return &exitCodeError{Code: 2, Err: fmt.Errorf("finalize: %w", err)}
	}
	if *asJSON {
		if err := json.NewEncoder(stdout).Encode(receipt); err != nil {
			return err
		}
	} else {
		fmt.Fprintf(stdout, "finalized %d process(es) in %s\n", len(receipt.Finalized), time.Duration(receipt.WaitNanos).Round(time.Millisecond))
	}
	if !receipt.Complete {
		return &exitCodeError{Code: 2, Err: fmt.Errorf("finalize: pid %s still running unfinalized; a kill now loses their records", formatUint64List(receipt.Pending))}
	}
	return nil
}

// requestFinalize creates the request file at path and waits for the
// controller to publish its receipt beside it.
func requestFinalize(path string, timeout time.Duration) (finalizeReceipt, error) {
	f, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY, 0644)
	if err != nil {
		return finalizeReceipt{}, err
	}
	if err := f.Close(); err != nil {
		return finalizeReceipt{}, err
	}
	deadline := time.Now().Add(timeout)
	for {
		data, err := os.ReadFile(path + ".done")
		if err == nil {
			var r finalizeReceipt
			if err := json.Unmarshal(data, &r); err != nil {
				return finalizeReceipt{}, fmt.Errorf("read %s.done: %w", path, err)
			}
			if r.Schema != finalizeReceiptSchema {
				return finalizeReceipt{}, fmt.Errorf("%s.done: receipt schema %d, want %d", path, r.Schema, finalizeReceiptSchema)
			}
			return r, nil
		}
		if !errors.Is(err, os.ErrNotExist) {
			return finalizeReceipt{}, err
		}
		if !time.Now().Before(deadline) {
			return finalizeReceipt{}, fmt.Errorf("no receipt at %s.done after %s: no capture started with --finalize-request=%s is running, or it has not answered yet", path, timeout, path)
		}
		time.Sleep(sessionWatchInterval)
	}
}
