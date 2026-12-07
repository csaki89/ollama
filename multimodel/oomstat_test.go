package multimodel

import (
	"path/filepath"
	"strings"
	"testing"
)

func TestReadMemEventsAndKillVerdict(t *testing.T) {
	dir := t.TempDir()
	oldRoot, oldSelf, oldProc := cgroupRoot, selfCgroup, ProcRoot
	t.Cleanup(func() { cgroupRoot, selfCgroup, ProcRoot = oldRoot, oldSelf, oldProc })
	cgroupRoot = filepath.Join(dir, "cg")
	selfCgroup = filepath.Join(dir, "self")
	ProcRoot = filepath.Join(dir, "proc")
	writeFile(t, selfCgroup, "0::/docker/abc\n")
	cg := filepath.Join(cgroupRoot, "docker", "abc")
	writeFile(t, filepath.Join(ProcRoot, "vmstat"), "nr_free_pages 10\noom_kill 3\n")
	writeFile(t, filepath.Join(ProcRoot, "meminfo"), "MemTotal:       1000 kB\nMemAvailable:    512 kB\n")
	writeFile(t, filepath.Join(cg, "memory.events"), "low 0\nhigh 0\nmax 7\noom 1\noom_kill 1\noom_group_kill 0\n")
	writeFile(t, filepath.Join(cg, "memory.current"), "4096\n")
	writeFile(t, filepath.Join(cg, "memory.max"), "max\n")

	before := ReadMemEvents()
	if !before.SysOK || before.SysOOMKill != 3 || !before.CgOK || before.CgOOMKill != 1 || before.CgOOM != 1 || before.CgMax != 7 ||
		before.MemAvailable != 512<<10 || before.CgCurrent != 4096 || before.CgLimit != 0 {
		t.Fatalf("read: %+v", before)
	}

	// nothing counted: a kill from outside
	if v, known := KillVerdict(before, ReadMemEvents()); !known || !strings.HasPrefix(v, "a signal from outside") {
		t.Fatalf("no OOM: %q %v", v, known)
	}
	// the system's OOM killer
	writeFile(t, filepath.Join(ProcRoot, "vmstat"), "oom_kill 4\n")
	if v, _ := KillVerdict(before, ReadMemEvents()); !strings.Contains(v, "system ran out of memory") {
		t.Fatalf("system OOM: %q", v)
	}
	// the cgroup's OOM killer (counted system-wide too) is named as the cgroup's
	writeFile(t, filepath.Join(cg, "memory.events"), "max 9\noom 2\noom_kill 2\n")
	writeFile(t, filepath.Join(cg, "memory.max"), "8192\n")
	after := ReadMemEvents()
	if v, _ := KillVerdict(before, after); !strings.Contains(v, "memory cgroup") || after.CgLimit != 8192 {
		t.Fatalf("cgroup OOM: %q %+v", v, after)
	}
	// no counts at all: unknown, nothing guessed
	if v, known := KillVerdict(MemEvents{}, MemEvents{}); known || !strings.HasPrefix(v, "unknown") {
		t.Fatalf("unknown: %q %v", v, known)
	}
}
