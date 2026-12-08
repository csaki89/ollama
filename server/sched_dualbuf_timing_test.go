package server

import (
	"bytes"
	"log/slog"
	"strings"
	"testing"
	"time"
)

// DECISIONS 145: a finished load logs its time before the runner's Load and the Load itself; a request without the times
// (not loaded by the scheduler) or without a dualbuf.yaml logs nothing
func TestDualbufLoadTiming(t *testing.T) {
	var buf bytes.Buffer
	old := slog.Default()
	slog.SetDefault(slog.New(slog.NewTextHandler(&buf, nil)))
	t.Cleanup(func() { slog.SetDefault(old) })

	// without a dualbuf.yaml: the stock log, no line
	none := dualbufTestScheduler(t, "")
	buf.Reset() // the config load logs its own line
	now := time.Now()
	req := &LlmRequest{model: &Model{ShortName: "m:latest"}, dualbufArrived: now.Add(-50 * time.Second), dualbufLoadStart: now.Add(-48 * time.Second)}
	none.dualbufLoadTiming(req)
	if strings.Contains(buf.String(), "load timing") {
		t.Fatalf("logged without a config: %s", buf.String())
	}

	s := dualbufTestScheduler(t, `
default:
  keep_alive: 5m
devices:
  gpu0: { backend: rocm, match: "aa:00.0", max_running: 1 }
`)
	buf.Reset()
	s.dualbufLoadTiming(req)
	out := buf.String()
	if !strings.Contains(out, "dualbuf: load timing") || !strings.Contains(out, "before_load=2s") || !strings.Contains(out, "load=48") {
		t.Fatalf("log: %s", out)
	}

	buf.Reset()
	s.dualbufLoadTiming(&LlmRequest{model: &Model{ShortName: "m:latest"}, dualbufArrived: now})
	if strings.Contains(buf.String(), "load timing") {
		t.Fatalf("logged without a Load start: %s", buf.String())
	}
}
