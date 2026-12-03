package multimodel

import (
	"path/filepath"
	"runtime"
	"strconv"
	"testing"
)

func withRoots(t *testing.T, sys, proc string) {
	t.Helper()
	oldSys, oldProc := SysfsRoot, ProcRoot
	SysfsRoot, ProcRoot = sys, proc
	t.Cleanup(func() { SysfsRoot, ProcRoot = oldSys, oldProc })
}

// a process's device memory on a card: the KFD's count (ROCm), the DRM fdinfo of its clients on that card (each client
// once, in its unit), the larger of the two
func TestProcessDeviceMemory(t *testing.T) {
	sys := fakeKFD(t, []kfdNode{{gpuID: 0}, {gpuID: 4242, locate: 0xaa << 8}, {gpuID: 5151, locate: 0xbb << 8}})
	proc := t.TempDir()
	withRoots(t, sys, proc)
	const pid = 77
	kfd := filepath.Join(sys, "class", "kfd", "kfd", "proc", strconv.Itoa(pid))
	// 8 GiB of ROCm allocations on card aa (a runner whose groups went on the device after its load)
	writeFile(t, filepath.Join(kfd, "vram_4242"), strconv.Itoa(8<<30)+"\n")
	fd := filepath.Join(proc, strconv.Itoa(pid), "fdinfo")
	// card bb: a Vulkan client, its fd duplicated (one client), and an older kernel's key on another client
	writeFile(t, filepath.Join(fd, "5"), "pos:\t0\ndrm-driver:\tamdgpu\ndrm-client-id:\t11\ndrm-pdev:\t0000:bb:00.0\ndrm-resident-vram:\t1048576 KiB\ndrm-total-vram:\t1048576 KiB\n")
	writeFile(t, filepath.Join(fd, "6"), "pos:\t0\ndrm-driver:\tamdgpu\ndrm-client-id:\t11\ndrm-pdev:\t0000:bb:00.0\ndrm-resident-vram:\t1048576 KiB\n")
	writeFile(t, filepath.Join(fd, "7"), "drm-client-id:\t12\ndrm-pdev:\t0000:bb:00.0\ndrm-memory-vram:\t3 MiB\n")
	// card aa: the render node of the ROCm process, counting less than the KFD
	writeFile(t, filepath.Join(fd, "8"), "drm-client-id:\t13\ndrm-pdev:\t0000:aa:00.0\ndrm-memory-vram:\t200 MiB\n")
	// not a DRM file
	writeFile(t, filepath.Join(fd, "0"), "pos:\t0\nflags:\t02\n")

	if v, src, ok := ProcessDeviceMemory(pid, "aa:00.0"); !ok || v != 8<<30 || src != "kfd" {
		t.Fatalf("card aa: %d %s %v", v, src, ok)
	}
	if v, src, ok := ProcessDeviceMemory(pid, "0000:bb:00.0"); !ok || v != 1<<30+3<<20 || src != "fdinfo" {
		t.Fatalf("card bb: %d %s %v", v, src, ok)
	}
	if _, _, ok := ProcessDeviceMemory(pid, "0000:cc:00.0"); ok {
		t.Fatal("a card the process has nothing on")
	}
	if _, _, ok := ProcessDeviceMemory(78, "0000:aa:00.0"); ok {
		t.Fatal("another process")
	}
	// the fdinfo larger than the KFD's count
	writeFile(t, filepath.Join(fd, "8"), "drm-client-id:\t13\ndrm-pdev:\t0000:aa:00.0\ndrm-resident-vram:\t9 GiB\n")
	if v, src, ok := ProcessDeviceMemory(pid, "0000:aa:00.0"); !ok || v != 9<<30 || src != "fdinfo" {
		t.Fatalf("card aa, fdinfo larger: %d %s %v", v, src, ok)
	}
}

// the card's own count (amdgpu sysfs), nothing without it
func TestCardVRAM(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("the PCI address directory name has colons")
	}
	sys := t.TempDir()
	withRoots(t, sys, t.TempDir())
	dev := filepath.Join(sys, "bus", "pci", "devices", "0000:aa:00.0")
	writeFile(t, filepath.Join(dev, "mem_info_vram_total"), strconv.Itoa(10<<30)+"\n")
	writeFile(t, filepath.Join(dev, "mem_info_vram_used"), strconv.Itoa(9<<30)+"\n")
	if total, used, ok := CardVRAM("aa:00.0"); !ok || total != 10<<30 || used != 9<<30 {
		t.Fatalf("card vram %d %d %v", total, used, ok)
	}
	if _, _, ok := CardVRAM("0000:bb:00.0"); ok {
		t.Fatal("a card without the files")
	}
}
