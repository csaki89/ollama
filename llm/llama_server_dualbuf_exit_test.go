package llm

import (
	"bytes"
	"log/slog"
	"os/exec"
	"runtime"
	"strings"
	"testing"
	"time"
)

// DECISIONS 143: a llama-server ended by a signal is logged with who ended it: Ollama (the caller of the stop), or a
// signal Ollama did not send, with the kernel's OOM counts
func TestDualbufExitReport(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("no signals")
	}
	var buf bytes.Buffer
	old := slog.Default()
	slog.SetDefault(slog.New(slog.NewTextHandler(&buf, &slog.HandlerOptions{Level: slog.LevelDebug})))
	t.Cleanup(func() { slog.SetDefault(old) })

	killed := func() (*exec.Cmd, error) {
		cmd := exec.Command("sleep", "30")
		if err := cmd.Start(); err != nil {
			t.Skip("no sleep:", err)
		}
		_ = cmd.Process.Kill() // as another process would: the runner does not note it
		return cmd, cmd.Wait()
	}

	// from outside
	s := &llamaServerRunner{loadStart: time.Now()}
	s.loadTracking.Store(true)
	cmd, err := killed()
	if sig := dualbufSignal(err); sig != "killed" {
		t.Fatalf("signal %q (%v)", sig, err)
	}
	s.dualbufExitReport(cmd, err)
	if out := buf.String(); !strings.Contains(out, "ended by a signal Ollama did not send") || !strings.Contains(out, "while_loading=true") {
		t.Fatalf("outside: %s", out)
	}

	// by Ollama: the stop notes its caller
	buf.Reset()
	s2 := &llamaServerRunner{loadStart: time.Now()}
	s2.loadTracking.Store(true)
	dualbufTestStopper(s2)
	cmd, err = killed()
	s2.dualbufExitReport(cmd, err)
	out := buf.String()
	if !strings.Contains(out, "Ollama stops the llama-server while it loads") || !strings.Contains(out, "ended by Ollama") ||
		!strings.Contains(out, "dualbufTestStopper") || strings.Contains(out, "did not send") {
		t.Fatalf("by Ollama: %s", out)
	}

	// an exit without a signal says nothing
	buf.Reset()
	if err := exec.Command("sh", "-c", "exit 3").Run(); dualbufSignal(err) != "" {
		t.Fatalf("exit status taken for a signal: %v", err)
	}
}

func dualbufTestStopper(s *llamaServerRunner) { s.dualbufNoteStop() }
