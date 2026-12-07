package multimodel

import (
	"bufio"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

// MemEvents is what the kernel counted about memory at one moment (DECISIONS 143): its OOM kills system-wide
// (/proc/vmstat oom_kill) and in this process' memory cgroup (memory.events oom_kill; oom: the limit could not be kept;
// max: the usage hit the limit), the available memory, and the cgroup's usage and limit. A runner killed by a signal is
// told apart by these: an OOM kill raises a count, a kill from another process does not. A missing file leaves its
// figure unknown (ok false), nothing is guessed.
type MemEvents struct {
	SysOOMKill   uint64
	SysOK        bool
	CgOOMKill    uint64
	CgOOM        uint64
	CgMax        uint64
	CgOK         bool
	MemAvailable uint64 // bytes, 0 = unknown
	CgCurrent    uint64 // bytes
	CgLimit      uint64 // bytes, 0 = no limit
}

// ReadMemEvents reads the counts now.
func ReadMemEvents() MemEvents {
	var e MemEvents
	if v, ok := keyValue(filepath.Join(ProcRoot, "vmstat"), "oom_kill", " "); ok {
		e.SysOOMKill, e.SysOK = v, true
	}
	if v, ok := keyValue(filepath.Join(ProcRoot, "meminfo"), "MemAvailable", ":"); ok {
		e.MemAvailable = v << 10 // kB
	}
	if dir, ok := memCgroupDir(); ok {
		k, ok1 := keyValue(filepath.Join(dir, "memory.events"), "oom_kill", " ")
		o, _ := keyValue(filepath.Join(dir, "memory.events"), "oom", " ")
		m, _ := keyValue(filepath.Join(dir, "memory.events"), "max", " ")
		if ok1 {
			e.CgOOMKill, e.CgOOM, e.CgMax, e.CgOK = k, o, m, true
		}
		e.CgCurrent, _ = readU64(filepath.Join(dir, "memory.current"))
		if lim, ok := readU64(filepath.Join(dir, "memory.max")); ok && lim < 1<<60 {
			e.CgLimit = lim
		}
	}
	return e
}

// memCgroupDir is this process' cgroup v2 directory (a runner process starts in it too).
func memCgroupDir() (string, bool) {
	data, err := os.ReadFile(selfCgroup)
	if err != nil {
		return "", false
	}
	for _, line := range strings.Split(string(data), "\n") {
		parts := strings.SplitN(line, ":", 3)
		if len(parts) == 3 && parts[0] == "0" && parts[1] == "" {
			dir := cgroupRoot + parts[2]
			if _, err := os.Stat(filepath.Join(dir, "memory.events")); err == nil {
				return dir, true
			}
		}
	}
	return "", false
}

// keyValue reads the number after key in a "key<sep>value" file.
func keyValue(path, key, sep string) (uint64, bool) {
	f, err := os.Open(path)
	if err != nil {
		return 0, false
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		k, v, ok := strings.Cut(sc.Text(), sep)
		if !ok || strings.TrimSpace(k) != key {
			continue
		}
		v = strings.TrimSpace(strings.TrimSuffix(strings.TrimSpace(v), "kB"))
		n, err := strconv.ParseUint(v, 10, 64)
		return n, err == nil
	}
	return 0, false
}

// KillVerdict says from the counts before (at the runner's start) and after (at its end) who killed a runner with a
// signal: the kernel's OOM killer (system-wide, or its memory cgroup's), or a process outside (no OOM count moved); known
// is false when the kernel gives neither count.
func KillVerdict(before, after MemEvents) (verdict string, known bool) {
	sys := after.SysOK && before.SysOK && after.SysOOMKill > before.SysOOMKill
	cg := after.CgOK && before.CgOK && after.CgOOMKill > before.CgOOMKill
	switch {
	case cg:
		return "the kernel's OOM killer of the memory cgroup (its limit was reached)", true
	case sys:
		return "the kernel's OOM killer (the system ran out of memory)", true
	case after.SysOK || after.CgOK:
		return "a signal from outside: the kernel counted no OOM kill (a user, a container or system watchdog, another process)", true
	}
	return "unknown: the kernel's OOM counts are not readable here", false
}
