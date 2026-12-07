package llm

import (
	"context"
	"errors"
	"log/slog"
	"os/exec"
	"runtime"
	"strings"
	"time"

	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/multimodel"
)

// Dual-buffer fork (DECISIONS 143): when a llama-server ends with a signal, the log says who ended it. Ollama stops a
// runner only through stopProcess, which notes its caller; any other signal came from outside, and the kernel's memory
// counts at the start and at the end tell an OOM kill (system-wide or the memory cgroup's) from a kill by another process.

// dualbufNoteStop records the first caller outside the runner that stops the process (Close, a reload, a failed load).
func (s *llamaServerRunner) dualbufNoteStop() {
	by := dualbufStopCaller()
	s.dualbufStoppedBy.CompareAndSwap(nil, &by)
	if s.loadTracking.Load() {
		slog.Info("dualbuf: Ollama stops the llama-server while it loads", "pid", s.Pid(), "by", by,
			"loading_for", time.Since(s.loadStart).Round(time.Millisecond))
	}
}

// dualbufStopCaller is the first function on the stack outside the runner's own methods.
func dualbufStopCaller() string {
	pcs := make([]uintptr, 16)
	n := runtime.Callers(3, pcs)
	frames := runtime.CallersFrames(pcs[:n])
	for {
		f, more := frames.Next()
		if !strings.Contains(f.Function, "llm.(*llamaServerRunner)") && !strings.HasSuffix(f.Function, "dualbufNoteStop") {
			name := f.Function
			if i := strings.LastIndex(name, "/"); i >= 0 {
				name = name[i+1:]
			}
			return name
		}
		if !more {
			return "unknown"
		}
	}
}

// dualbufSignal is the signal that ended the process ("" when it exited by itself).
func dualbufSignal(err error) string {
	var ee *exec.ExitError
	if !errors.As(err, &ee) || ee.ProcessState == nil {
		return ""
	}
	if st := ee.ProcessState.String(); strings.HasPrefix(st, "signal: ") {
		return strings.TrimPrefix(st, "signal: ")
	}
	return ""
}

// dualbufExitReport logs who ended a process that a signal ended.
func (s *llamaServerRunner) dualbufExitReport(cmd *exec.Cmd, err error) {
	sig := dualbufSignal(err)
	if sig == "" {
		return
	}
	pid := 0
	if cmd != nil && cmd.Process != nil {
		pid = cmd.Process.Pid
	}
	loading := s.loadTracking.Load()
	ran := time.Since(s.loadStart).Round(time.Millisecond)
	if by := s.dualbufStoppedBy.Load(); by != nil {
		level := slog.LevelDebug // an unload
		if loading {
			level = slog.LevelInfo
		}
		slog.Log(context.Background(), level, "dualbuf: llama-server ended by Ollama", "pid", pid, "signal", sig, "by", *by, "while_loading", loading, "ran", ran)
		return
	}
	before, after := s.dualbufMemAtStart, multimodel.ReadMemEvents()
	verdict, _ := multimodel.KillVerdict(before, after)
	args := []any{"pid", pid, "signal", sig, "by", verdict, "while_loading", loading, "ran", ran}
	if after.SysOK && before.SysOK {
		args = append(args, "oom_kills_system", after.SysOOMKill-min(after.SysOOMKill, before.SysOOMKill))
	}
	if after.CgOK && before.CgOK {
		args = append(args, "oom_kills_cgroup", after.CgOOMKill-min(after.CgOOMKill, before.CgOOMKill),
			"cgroup_limit_hits", after.CgMax-min(after.CgMax, before.CgMax))
	}
	if after.MemAvailable > 0 {
		args = append(args, "mem_available", format.HumanBytes2(after.MemAvailable))
	}
	if after.CgCurrent > 0 {
		args = append(args, "cgroup_used", format.HumanBytes2(after.CgCurrent))
	}
	if after.CgLimit > 0 {
		args = append(args, "cgroup_limit", format.HumanBytes2(after.CgLimit))
	}
	slog.Warn("dualbuf: llama-server ended by a signal Ollama did not send", args...)
}
