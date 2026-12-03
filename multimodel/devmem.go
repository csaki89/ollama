package multimodel

import (
	"bufio"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

// The device memory as the kernel counts it (docs/DECISIONS.md 135): what a runner process holds on a card, and what the
// card has in use. The scheduler and /api/ps use these where the kernel gives them, not only what a runner logged at its
// load (the groups a flex or dual-buffer model puts on the device later, the memory a parked runner keeps there). The card
// is found by its PCI address, nothing is card specific; where the kernel has no such figure (another OS, another driver)
// ok is false and the runner's own figure stays.

// ProcRoot is the procfs mount the DRM fdinfo of a process is read from (a test sets another).
var ProcRoot = "/proc"

// ProcessDeviceMemory is the device memory (VRAM) process pid holds on the card with the PCI address pci: the larger of
// the KFD's count (class/kfd/kfd/proc/<pid>/vram_<gpu_id>: the ROCm allocations) and the DRM fdinfo of its open files
// (drm-resident-vram, older kernels drm-memory-vram, of the clients on that card: Vulkan, and ROCm where the driver counts
// it there); src names the figure used. ok is false when neither is there.
func ProcessDeviceMemory(pid int, pci string) (bytes uint64, src string, ok bool) {
	if pid <= 0 || pci == "" {
		return 0, "", false
	}
	pci = normPCI(pci)
	if v, found := kfdProcessVRAM(SysfsRoot, pid, pci); found {
		bytes, src, ok = v, "kfd", true
	}
	if v, found := fdinfoVRAM(ProcRoot, pid, pci); found && (!ok || v > bytes) {
		bytes, src, ok = v, "fdinfo", true
	}
	return bytes, src, ok
}

// kfdProcessVRAM reads the KFD's VRAM count of a process on the card (its topology node by PCI address, the node's gpu_id).
func kfdProcessVRAM(sysfsRoot string, pid int, pci string) (uint64, bool) {
	node, ok := KFDNodes(sysfsRoot)[pci]
	if !ok {
		return 0, false
	}
	nodes := filepath.Join(sysfsRoot, "class", "kfd", "kfd", "topology", "nodes", strconv.Itoa(node))
	id, err := os.ReadFile(filepath.Join(nodes, "gpu_id"))
	if err != nil {
		return 0, false
	}
	data, err := os.ReadFile(filepath.Join(sysfsRoot, "class", "kfd", "kfd", "proc", strconv.Itoa(pid), "vram_"+strings.TrimSpace(string(id))))
	if err != nil {
		return 0, false
	}
	v, err := strconv.ParseUint(strings.TrimSpace(string(data)), 10, 64)
	return v, err == nil
}

// fdinfoVRAM sums the VRAM of the DRM clients of a process on the card (each client once: an fd duplicated keeps its
// drm-client-id).
func fdinfoVRAM(procRoot string, pid int, pci string) (uint64, bool) {
	dir := filepath.Join(procRoot, strconv.Itoa(pid), "fdinfo")
	entries, err := os.ReadDir(dir)
	if err != nil {
		return 0, false
	}
	seen := map[string]bool{}
	var sum uint64
	found := false
	for _, e := range entries {
		c, ok := readDRMClient(filepath.Join(dir, e.Name()))
		if !ok || normPCI(c.pdev) != pci || seen[c.id] {
			continue
		}
		seen[c.id] = true
		sum += c.vram
		found = true
	}
	return sum, found
}

type drmClient struct {
	id, pdev string
	vram     uint64
}

// readDRMClient parses one fdinfo file of a DRM client (drm-usage-stats): drm-client-id, drm-pdev and its VRAM
// (drm-resident-vram*, or the older drm-memory-vram*), with the unit (none, KiB, MiB, GiB).
func readDRMClient(path string) (drmClient, bool) {
	f, err := os.Open(path)
	if err != nil {
		return drmClient{}, false
	}
	defer f.Close()
	var c drmClient
	var resident, memory uint64
	hasResident, hasMemory := false, false
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		k, v, ok := strings.Cut(sc.Text(), ":")
		if !ok {
			continue
		}
		v = strings.TrimSpace(v)
		switch {
		case k == "drm-client-id":
			c.id = v
		case k == "drm-pdev":
			c.pdev = v
		case strings.HasPrefix(k, "drm-resident-vram"):
			resident += fdinfoBytes(v)
			hasResident = true
		case strings.HasPrefix(k, "drm-memory-vram"):
			memory += fdinfoBytes(v)
			hasMemory = true
		}
	}
	if c.id == "" || c.pdev == "" || (!hasResident && !hasMemory) {
		return drmClient{}, false
	}
	c.vram = memory
	if hasResident {
		c.vram = resident
	}
	return c, true
}

func fdinfoBytes(v string) uint64 {
	num, unit, _ := strings.Cut(v, " ")
	n, err := strconv.ParseUint(strings.TrimSpace(num), 10, 64)
	if err != nil {
		return 0
	}
	switch strings.TrimSpace(unit) {
	case "KiB":
		return n << 10
	case "MiB":
		return n << 20
	case "GiB":
		return n << 30
	}
	return n
}

// CardVRAM is the VRAM of the card with the PCI address pci as its kernel driver counts it (amdgpu sysfs
// mem_info_vram_total and mem_info_vram_used: every process and the driver itself); ok is false without these files.
func CardVRAM(pci string) (total, used uint64, ok bool) {
	if pci == "" {
		return 0, 0, false
	}
	dir := filepath.Join(SysfsRoot, "bus", "pci", "devices", normPCI(pci))
	read := func(name string) (uint64, bool) {
		data, err := os.ReadFile(filepath.Join(dir, name))
		if err != nil {
			return 0, false
		}
		v, err := strconv.ParseUint(strings.TrimSpace(string(data)), 10, 64)
		return v, err == nil
	}
	total, okT := read("mem_info_vram_total")
	used, okU := read("mem_info_vram_used")
	if !okT || !okU || total == 0 {
		return 0, 0, false
	}
	return total, used, true
}
