// Command advisecorpus consumes retained trajectory files and an optional exact
// advice sidecar. Without a sidecar it reports NOT_EVALUATED, never a missed lead.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
)

func run(stdout io.Writer) error {
	root := flag.String("root", ".", "base directory for relative artifact paths")
	linkName := flag.String("link", "", "existing corpus-advise-link/v1 JSON sidecar")
	flag.Parse()
	if flag.NArg() == 0 {
		return fmt.Errorf("provide retained NDJSON trajectory files")
	}
	var link *advise.Link
	if *linkName != "" {
		f, err := os.Open(*linkName)
		if err != nil {
			return err
		}
		link, err = advise.DecodeLink(f)
		f.Close()
		if err != nil {
			return err
		}
	}
	var results []advise.Result
	matched := false
	seen := map[string]bool{}
	for _, name := range flag.Args() {
		f, err := os.Open(name)
		if err != nil {
			return err
		}
		records, err := advise.Decode(f)
		f.Close()
		if err != nil {
			return fmt.Errorf("%s: %w", name, err)
		}
		for _, record := range records {
			var id string
			if err := json.Unmarshal(record["id"], &id); err != nil {
				return err
			}
			if seen[id] {
				return fmt.Errorf("duplicate record id %q", id)
			}
			seen[id] = true
			var selected *advise.Link
			if link != nil && id == link.RecordID {
				selected = link
				matched = true
			}
			result, err := advise.Consume(*root, record, selected)
			if err != nil {
				return fmt.Errorf("%s: %w", name, err)
			}
			results = append(results, result)
		}
	}
	if link != nil && !matched {
		return fmt.Errorf("advice link record %q not found", link.RecordID)
	}
	encoder := json.NewEncoder(stdout)
	for _, result := range results {
		if err := encoder.Encode(result); err != nil {
			return err
		}
	}
	return nil
}
func main() {
	if err := run(os.Stdout); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
