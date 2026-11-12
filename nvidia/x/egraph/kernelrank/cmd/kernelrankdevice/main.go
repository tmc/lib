// Kernelrankdevice measures how far the stock kernel cost models are from
// one CUDA device, on a small fixed suite of kernel decisions.
//
//	kernelrankdevice -o corpus.jsonl [-n 10] [-l2-bytes N] [-driver V] [-contention TEXT]
//	kernelrankdevice -score corpus.jsonl [-v]
//
// With -o it runs the suite on the first CUDA device and writes two
// files that must not exist: the corpus, in package kernelrank's format,
// and beside it a raw sample log (-raw, by default the corpus name with
// .raw.jsonl). Then it prints the report. With -score it prints the
// report for a corpus that already exists and needs no device. Without a
// CUDA device, -o fails and says so.
//
// # The suite
//
// A decision is a set of candidates that compute the same thing. The
// suite is the table in suite.go: sweeps that trade bytes against FLOPs,
// line loads over working sets around the L2 size, one workload over
// grids that reach different shares of the SMs, one sweep at several
// block sizes, a matrix-vector loop at several unroll factors, and one
// sweep in one launch or several. The last is recorded twice, as the sum
// of its kernels' durations and as the span from first entry to last
// exit, which includes the gaps between launches.
//
// Times are differences of %globaltimer read inside the kernels: the
// latest block exit minus the earliest block entry. No host clock enters
// a sample. Each decision is run in rounds, every candidate once per
// round and the direction alternating, two untimed rounds and then -n
// timed ones. The first candidate runs twice in every round; its second
// run is the decision's A/A null arm and is recorded as the control. Every
// candidate's output is checked once before timing.
//
// A sample cites its line of the raw log and that line's SHA-256. The
// corpus records the device as the driver names it, the driver and
// compiler versions, the compiler flags, the digest of each candidate's
// source and the registers, shared memory and frame of each kernel as
// its cubin states them. It waives what the collector does not have: the
// blocks per SM the device actually held, and a stall profile. The L2
// capacity is recorded only when given with -l2-bytes, as unverified.
//
// # The report
//
// For each stock model the report gives the ranking tally of
// [kernelrank.Score], over all pairs and over the pairs with a held-out
// candidate (every second candidate of a decision). The stock models are
// the arithmetic of stepplan's local cost model at its default constants,
// the arithmetic of cudalower's estimate with the device's ceiling, and
// kernelrank's structural model calibrated on the corpus's fit
// candidates. For the structural model only the held-out tally is a test.
// Two candidates whose medians differ by less than the decision's noise
// floor, [kernelrank.Decision.Floor], are a tie in the tally.
//
// After the tallies the report lists, for the two forms that are
// formulas for a time, each candidate's predicted and measured time and
// their ratio. The list is raw and labelled so: this command computes no
// summary of it. The structural model computes a time but exposes only
// the ratio of two, so it has no row.
//
// # What the numbers mean
//
// A tally, and a ratio of predicted to measured time, describe these
// models on this suite, on the one device the corpus names, under the
// compiler and driver it names, on the day it was taken, at the boundary
// each decision states. They are not an accuracy claim for the models in
// general, for another device, for kernels unlike the suite's, or for a
// serving workload: the suite holds a few dozen planted candidates chosen
// so that the features kernelrank extracts apply to them. A candidate a
// model declines to price is listed as not priced and has no ratio; a
// pair it declines is counted unknown or illegal, not wrong. The work of
// each candidate is arithmetic on its source, not a measurement, and an
// error in that arithmetic appears here as model error. The measured
// time is a median of device-clock differences; the host and the device
// share memory on some products, and a slow sample there widens the
// noise floor without moving the median.
package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"log"
	"os"
	"strings"

	"github.com/tmc/lib/nvidia/x/egraph/kernelrank"
)

var (
	out        = flag.String("o", "", "corpus file to collect into; must not exist")
	rawPath    = flag.String("raw", "", "raw sample log; must not exist (default: the corpus name with .raw.jsonl)")
	score      = flag.String("score", "", "score an existing corpus file instead of collecting")
	samples    = flag.Int("n", 10, "timed samples per candidate, at least 10")
	l2Bytes    = flag.Int64("l2-bytes", 0, "L2 cache capacity of the device, recorded as unverified")
	driverVer  = flag.String("driver", "", "kernel driver version, as nvidia-smi reports it")
	contention = flag.String("contention", "not stated", "what else could use the device during the run")
	id         = flag.String("id", "device-suite", "prefix of the decision IDs")
	verbose    = flag.Bool("v", false, "list every scored pair and candidate")
)

func main() {
	log.SetFlags(0)
	log.SetPrefix("kernelrankdevice: ")
	flag.Parse()
	if err := run(); err != nil {
		log.Fatal(err)
	}
}

func run() error {
	if (*out == "") == (*score == "") || flag.NArg() != 0 {
		return errors.New("usage: kernelrankdevice -o corpus.jsonl | -score corpus.jsonl")
	}
	if *score != "" {
		f, err := os.Open(*score)
		if err != nil {
			return err
		}
		defer f.Close()
		ds, err := kernelrank.Read(f)
		if err != nil {
			return err
		}
		report(os.Stdout, ds, *verbose)
		return nil
	}
	if *rawPath == "" {
		*rawPath = strings.TrimSuffix(*out, ".jsonl") + ".raw.jsonl"
	}
	raw, err := os.OpenFile(*rawPath, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o644)
	if err != nil {
		return err
	}
	defer raw.Close()
	ds, err := collect(raw, options{id: *id, samples: *samples, l2Bytes: *l2Bytes, driver: *driverVer, contention: *contention, rawName: *rawPath})
	if errors.Is(err, errNoDevice) {
		os.Remove(*rawPath) // nothing was written to it
	}
	if err != nil {
		return fmt.Errorf("collect: %w", err)
	}
	if err := raw.Close(); err != nil {
		return err
	}
	if err := writeCorpus(*out, ds); err != nil {
		return err
	}
	report(os.Stdout, ds, *verbose)
	return nil
}

// writeCorpus writes ds to a new file, one decision per line.
func writeCorpus(name string, ds []kernelrank.Decision) error {
	f, err := os.OpenFile(name, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o644)
	if err != nil {
		return err
	}
	enc := json.NewEncoder(f)
	for _, d := range ds {
		if err := enc.Encode(d); err != nil {
			f.Close()
			return fmt.Errorf("write corpus: %w", err)
		}
	}
	return f.Close()
}
