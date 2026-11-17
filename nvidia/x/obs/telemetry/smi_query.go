package telemetry

import (
	"bytes"
	"context"
	"encoding/csv"
	"fmt"
	"strings"
)

// Query runs nvidia-smi -q -x, found in $PATH, and parses its output.
// If nvidia-smi exits with a nonzero status, the error is an *[Error].
func Query(ctx context.Context) (*Log, error) {
	out, err := run(ctx, "-q", "-x")
	if err != nil {
		return nil, err
	}
	return Parse(bytes.NewReader(out))
}

// QueryCSV runs nvidia-smi with args (appending "--format=csv,noheader,nounits"
// when no "--format=" flag is present) and returns trimmed CSV rows.
// Empty output returns nil, nil. If nvidia-smi exits with a nonzero status,
// the error is an *[Error].
func QueryCSV(ctx context.Context, args []string, opts ...SMIOption) ([][]string, error) {
	fullArgs := append([]string(nil), args...)
	hasFormat := false
	for _, a := range fullArgs {
		if strings.HasPrefix(a, "--format=") || a == "--format" {
			hasFormat = true
			break
		}
	}
	if !hasFormat {
		fullArgs = append(fullArgs, "--format=csv,noheader,nounits")
	}
	out, err := RunSMI(ctx, fullArgs, opts...)
	if err != nil {
		return nil, err
	}
	return parseSMICSV(out)
}

func parseSMICSV(out []byte) ([][]string, error) {
	trimmed := bytes.TrimSpace(out)
	if len(trimmed) == 0 {
		return nil, nil
	}
	r := csv.NewReader(bytes.NewReader(trimmed))
	r.FieldsPerRecord = -1
	r.LazyQuotes = true
	rawRows, err := r.ReadAll()
	if err != nil {
		return nil, fmt.Errorf("parse nvidia-smi csv: %w", err)
	}
	rows := make([][]string, 0, len(rawRows))
	for _, row := range rawRows {
		nonEmpty := false
		for i := range row {
			row[i] = strings.TrimSpace(row[i])
			if row[i] != "" {
				nonEmpty = true
			}
		}
		if nonEmpty {
			rows = append(rows, row)
		}
	}
	return rows, nil
}
