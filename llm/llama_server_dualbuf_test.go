package llm

import (
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/ml"
)

func TestApplyArgOverrides(t *testing.T) {
	base := []string{"--model", "m", "-b", "512", "-ub", "512", "--flash-attn", "auto"}
	got := applyArgOverrides(slices.Clone(base), map[string][]string{"-ub": {"128"}, "--flash-attn": {"on"}, "-t": {"6"}})
	want := []string{"--model", "m", "-b", "512", "-ub", "128", "--flash-attn", "on", "-t", "6"}
	if !slices.Equal(got, want) {
		t.Fatalf("got %v want %v", got, want)
	}
	if got := applyArgOverrides(slices.Clone(base), nil); !slices.Equal(got, base) {
		t.Fatalf("nil overrides changed the args: %v", got)
	}
	// a flag at the end without its value is not overwritten past the end
	tail := []string{"--model", "m", "-ub"}
	if got := applyArgOverrides(slices.Clone(tail), map[string][]string{"-ub": {"64"}}); !slices.Equal(got, []string{"--model", "m", "-ub", "-ub", "64"}) {
		t.Fatalf("tail: %v", got)
	}
}

func TestOffloadsToCPU(t *testing.T) {
	s := &llamaServerRunner{}
	if s.OffloadsToCPU() {
		t.Fatal("a CPU-only runner does not offload to the CPU")
	}
	s.gpus = make([]ml.DeviceInfo, 1)
	s.totalLayers, s.gpuLayers = 29, 29
	if s.OffloadsToCPU() {
		t.Fatal("all layers on the GPU")
	}
	s.gpuLayers = 20
	if !s.OffloadsToCPU() {
		t.Fatal("20/29 layers")
	}
	s.gpuLayers, s.gpuLayerOverflow = 29, 3
	if !s.OffloadsToCPU() {
		t.Fatal("overflowing layers")
	}
}

func TestZonesStateLiveVRAM(t *testing.T) {
	s := &llamaServerRunner{vramByDevice: map[string]uint64{}, systemFreeAtLoad: map[string]uint64{}}
	s.gpus = []ml.DeviceInfo{{Name: "Vulkan0"}}
	w := &memoryParsingWriter{inner: io.Discard, runner: s}
	lines := "load_tensors:      Vulkan0 model buffer size =   934.69 MiB\n" +
		"llama_kv_cache:      Vulkan0 KV buffer size =   112.00 MiB\n" +
		"sched_reserve:      Vulkan0 compute buffer size =   300.00 MiB\n"
	if _, err := w.Write([]byte(lines)); err != nil {
		t.Fatal(err)
	}
	before := s.VRAMByGPU(s.gpus[0].DeviceID)
	mib := func(f float64) uint64 { return uint64(f * 1024 * 1024) }
	if before != mib(934.69)+mib(112)+mib(300) {
		t.Fatalf("load accounting %d", before)
	}
	// the KV grew to 224 MiB on the device (copied from the laptop log), an SWA part keeps 50 MiB
	z := "zones_log_state: zones_state (KV 4096 -> 8192 cells, 0 flex steps off, 0 back): weights GPU 935 MiB (88%), CPU 125 MiB; flex 0/0 layers on the GPU; KV 8192 cells (24 used, 224 MiB on the device); fixed on the device: SWA K/V 50 MiB; device free: booked -, driver 5899, sysfs - MiB (budget - MiB, margin 0 MiB)\n"
	if _, err := w.Write([]byte(z)); err != nil {
		t.Fatal(err)
	}
	want := uint64(935+224+50+300) << 20
	if got := s.VRAMByGPU(s.gpus[0].DeviceID); got != want {
		t.Fatalf("live %d want %d", got, want)
	}
	if _, vram := s.MemorySize(); vram != want {
		t.Fatalf("MemorySize vram %d want %d", vram, want)
	}
	// a later load line does not lose the live value
	if _, err := w.Write([]byte("sched_reserve:      Vulkan0 compute buffer size =   300.00 MiB\n")); err != nil {
		t.Fatal(err)
	}
	if got := s.VRAMByGPU(s.gpus[0].DeviceID); got != want {
		t.Fatalf("after another buffer line %d want %d", got, want)
	}
}

// a parked runner (DECISIONS 140): its own device figure is what the zones line of the parked state shows there, 0 until
// that line is read (the buffers of the load and the zones line before the park no longer count); unparked with only the
// parked line read, the buffers of the load stand until the line of the unpark; a zones line split by a pipe read is read whole
func TestZonesStateParked(t *testing.T) {
	s := &llamaServerRunner{vramByDevice: map[string]uint64{}, systemFreeAtLoad: map[string]uint64{}}
	s.gpus = []ml.DeviceInfo{{Name: "ROCm0"}}
	w := &memoryParsingWriter{inner: io.Discard, runner: s}
	write := func(l string) {
		t.Helper()
		if _, err := w.Write([]byte(l)); err != nil {
			t.Fatal(err)
		}
	}
	write("load_tensors:        ROCm0 model buffer size =  8616.00 MiB\n" +
		"llama_kv_cache:        ROCm0 KV buffer size =   212.00 MiB\n" +
		"sched_reserve:        ROCm0 compute buffer size =   185.00 MiB\n")
	load := uint64(8616+212+185) << 20
	zline := func(what string, w, kv int, fixed string) string {
		return fmt.Sprintf("zones_log_state: zones_state (%s): weights GPU %d MiB (100%%), CPU 0 MiB; flex 0/0 layers on the GPU; KV 8192 cells (6176 used, %d MiB on the device)%s; device free: booked -, driver 556, sysfs 572 MiB (budget - MiB, margin 0 MiB)\n", what, w, kv, fixed)
	}
	write(zline("KV 4096 -> 8192 cells, 0 flex steps off, 0 back", 8616, 397, ""))
	dev := s.gpus[0].DeviceID
	if got := s.VRAMByGPU(dev); got != load-212<<20+397<<20 {
		t.Fatalf("before the park %d MiB", got>>20)
	}
	// the park answer before its zones line (or the line missed): nothing of the model on the device by its own figure
	s.dualbufPark.parked = true
	w.updateRunnerMemoryLocked()
	if got := s.VRAMByGPU(dev); got != 0 {
		t.Fatalf("parked, no parked line yet: %d MiB", got>>20)
	}
	if _, vram := s.MemorySize(); vram != 0 {
		t.Fatalf("parked MemorySize vram %d MiB", vram>>20)
	}
	// the parked line, split in two writes: a part that stays on the device counts
	l := zline("parked", 0, 0, "; fixed on the device: recurrent 50 MiB")
	write(l[:60])
	write(l[60:])
	if got := s.VRAMByGPU(dev); got != 50<<20 {
		t.Fatalf("parked line: %d MiB", got>>20)
	}
	// the unpark answer before its zones line: the buffers of the load
	s.dualbufPark.parked = false
	w.updateRunnerMemoryLocked()
	if got := s.VRAMByGPU(dev); got != load {
		t.Fatalf("unparked, no unpark line yet: %d MiB", got>>20)
	}
	write(zline("unparked", 8616, 397, ""))
	if got := s.VRAMByGPU(dev); got != load-212<<20+397<<20 {
		t.Fatalf("after the unpark %d MiB", got>>20)
	}
}

func TestHostUnchargedFromLog(t *testing.T) {
	s := &llamaServerRunner{}
	s.parseParkLocked([]byte("srv  server_run_i: host memory: 3120 MiB in backend host buffers, 3120 MiB not charged to the cgroup\n"))
	if got := s.HostUncharged(); got != 3120<<20 {
		t.Fatalf("got %d want %d", got, uint64(3120)<<20)
	}
	s.parseParkLocked([]byte("srv  server_run_i: host memory: 900 MiB in backend host buffers, 0 MiB not charged to the cgroup\n"))
	if got := s.HostUncharged(); got != 0 {
		t.Fatalf("a charged (ROCm) report must give 0, got %d", got)
	}
}

// a model that moves between GPUs in process: the other GPUs' backends load too, every card visible to its own backend
// only, the active device's backend first
func TestDualbufExtraDevices(t *testing.T) {
	rocmDir, vkDir := t.TempDir(), t.TempDir()
	for _, f := range []string{filepath.Join(rocmDir, "libggml-hip.so"), filepath.Join(vkDir, "libggml-vulkan.so")} {
		if err := os.WriteFile(f, nil, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	active := ml.DeviceInfo{DeviceID: ml.DeviceID{ID: "1", Library: "ROCm"}, LibraryPath: []string{rocmDir}}
	other := ml.DeviceInfo{DeviceID: ml.DeviceID{ID: "2", Library: "Vulkan"}, LibraryPath: []string{vkDir}}
	libs0 := ml.LibraryPaths([]ml.DeviceInfo{active})
	env0 := ml.GetDevicesEnv([]ml.DeviceInfo{active})
	if libs, env := dualbufExtraDevices([]ml.DeviceInfo{active}, nil, libs0, env0); len(libs) != len(libs0) || len(env) != len(env0) {
		t.Fatal("without extra devices nothing changes")
	}
	libs, env := dualbufExtraDevices([]ml.DeviceInfo{active}, []ml.DeviceInfo{other}, libs0, env0)
	if !slices.Contains(libs, rocmDir) || !slices.Contains(libs, vkDir) {
		t.Fatalf("library paths %v", libs)
	}
	if env["GGML_VK_VISIBLE_DEVICES"] != "2" {
		t.Fatalf("vulkan sees only its card: %v", env)
	}
	rocmSeen := false
	for k, v := range env {
		if strings.Contains(k, "VISIBLE_DEVICES") && k != "GGML_VK_VISIBLE_DEVICES" && v == "1" {
			rocmSeen = true
		}
	}
	if !rocmSeen {
		t.Fatalf("rocm sees only its card: %v", env)
	}
	want := filepath.Join(rocmDir, "libggml-hip.so") + string(filepath.ListSeparator) + filepath.Join(vkDir, "libggml-vulkan.so")
	if env["GGML_BACKEND_PATH"] != want {
		t.Fatalf("backends %q, want the active one first %q", env["GGML_BACKEND_PATH"], want)
	}
}

func TestRenameDeviceBuffers(t *testing.T) {
	b := map[memoryBufferKey]memoryBuffer{
		{backend: "ROCm0", kind: "model"}:  {bytes: 10},
		{backend: "ROCm0", kind: "KV"}:     {bytes: 2},
		{backend: "CPU_REPACK", kind: "x"}: {bytes: 3},
	}
	renameDeviceBuffers(b, "ROCm0", "Vulkan0")
	if b[memoryBufferKey{backend: "Vulkan0", kind: "model"}].bytes != 10 || b[memoryBufferKey{backend: "Vulkan0", kind: "KV"}].bytes != 2 || len(b) != 3 {
		t.Fatalf("renamed: %v", b)
	}
}

// two ROCm cards in a process: both visible to the ROCm runtime by their view ordinals, the active one first
func TestDualbufExtraDevicesTwoROCm(t *testing.T) {
	view := map[string]string{"HSA_OVERRIDE_GFX_VERSION_2": "10.3.0"}
	active := ml.DeviceInfo{DeviceID: ml.DeviceID{ID: "0000:cc:00.0", Library: "ROCm"}, FilterID: "1", RunnerEnvOverrides: view}
	other := ml.DeviceInfo{DeviceID: ml.DeviceID{ID: "0000:aa:00.0", Library: "ROCm"}, FilterID: "0", RunnerEnvOverrides: view}
	_, env := dualbufExtraDevices([]ml.DeviceInfo{active}, []ml.DeviceInfo{other}, nil, nil)
	got := ""
	for k, v := range env {
		if strings.Contains(k, "VISIBLE_DEVICES") && strings.Contains(v, ",") {
			got = v
		}
	}
	if got != "1,0" || env["HSA_OVERRIDE_GFX_VERSION_2"] != "10.3.0" {
		t.Fatalf("env %v", env)
	}
}

// a mixed ROCm + Vulkan config: a runner placed on the Vulkan card loads the Vulkan backend first and the HIP backend of
// its list's ROCm card (in-process moves), with the ROCm card's own variables; a runner of the Vulkan card alone gets
// no ROCm variable and only the Vulkan backend
func TestDualbufMixedROCmVulkanRunners(t *testing.T) {
	rocmDir, vkDir := t.TempDir(), t.TempDir()
	for _, f := range []string{filepath.Join(rocmDir, "libggml-hip.so"), filepath.Join(vkDir, "libggml-vulkan.so")} {
		if err := os.WriteFile(f, nil, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	rocmEnv := map[string]string{"HSA_OVERRIDE_GFX_VERSION_2": "10.3.0"}
	rocm := ml.DeviceInfo{DeviceID: ml.DeviceID{ID: "0000:aa:00.0", Library: "ROCm"}, FilterID: "1", LibraryPath: []string{rocmDir}, RunnerEnvOverrides: rocmEnv}
	vk := ml.DeviceInfo{DeviceID: ml.DeviceID{ID: "0", Library: "Vulkan"}, LibraryPath: []string{vkDir}}

	// the Vulkan card alone
	libs0, env0 := ml.LibraryPaths([]ml.DeviceInfo{vk}), ml.GetDevicesEnv([]ml.DeviceInfo{vk})
	libs, env := dualbufExtraDevices([]ml.DeviceInfo{vk}, nil, libs0, env0)
	if slices.Contains(libs, rocmDir) {
		t.Fatalf("vulkan alone: library paths %v", libs)
	}
	for k := range env {
		if strings.HasPrefix(k, "HSA_OVERRIDE_GFX_VERSION") || k == "ROCR_VISIBLE_DEVICES" || k == "HIP_VISIBLE_DEVICES" {
			t.Fatalf("vulkan alone gets a ROCm variable: %v", env)
		}
	}

	// placed on the Vulkan card, the ROCm card of its list in the process too
	libs, env = dualbufExtraDevices([]ml.DeviceInfo{vk}, []ml.DeviceInfo{rocm}, libs0, env0)
	want := filepath.Join(vkDir, "libggml-vulkan.so") + string(filepath.ListSeparator) + filepath.Join(rocmDir, "libggml-hip.so")
	if env["GGML_BACKEND_PATH"] != want || !slices.Contains(libs, rocmDir) || !slices.Contains(libs, vkDir) {
		t.Fatalf("vulkan first: backends %q libs %v", env["GGML_BACKEND_PATH"], libs)
	}
	if env["HSA_OVERRIDE_GFX_VERSION_2"] != "10.3.0" || env["GGML_VK_VISIBLE_DEVICES"] != "0" {
		t.Fatalf("each backend its own card: %v", env)
	}
}

// the runner passes several backends in GGML_BACKEND_PATH (a PATH-like list): the llama.cpp patch must split it, or
// the whole list is taken as one file name and no GPU backend loads (patch 003 lacked that hunk)
func TestDualbufPatchSplitsBackendPath(t *testing.T) {
	b, err := os.ReadFile(filepath.Join("..", "llama", "compat", "003-dual-buffer.patch"))
	if err != nil {
		t.Fatal(err)
	}
	p := string(b)
	i := strings.Index(p, "+++ b/ggml/src/ggml-backend-reg.cpp")
	if i < 0 {
		t.Fatal("patch 003 does not change ggml-backend-reg.cpp")
	}
	hunk := p[i:]
	if j := strings.Index(hunk, "\ndiff --git"); j > 0 {
		hunk = hunk[:j]
	}
	for _, s := range []string{`std::getenv("GGML_BACKEND_PATH")`, "paths.find(sep, start)", "+                ggml_backend_load(path.c_str());"} {
		if !strings.Contains(hunk, s) {
			t.Fatalf("patch 003: the GGML_BACKEND_PATH list is not split (%q missing)", s)
		}
	}
}

// patch003Hunk is the part of patch 003 that changes file (up to the next file)
func patch003Hunk(t *testing.T, file string) string {
	t.Helper()
	b, err := os.ReadFile(filepath.Join("..", "llama", "compat", "003-dual-buffer.patch"))
	if err != nil {
		t.Fatal(err)
	}
	p := string(b)
	i := strings.Index(p, "+++ b/"+file)
	if i < 0 {
		t.Fatalf("patch 003 does not change %s", file)
	}
	hunk := p[i:]
	if j := strings.Index(hunk, "\ndiff --git"); j > 0 {
		hunk = hunk[:j]
	}
	return hunk
}

// a duplicated weight (a tied output) gets a park copy too: a parked model leaves no weight on the device and can move
// between GPUs; the Vulkan compute queue goes on the VM the ROCm runtime of the process acquired (decision 129)
func TestDualbufPatchParkCopiesAndSharedVM(t *testing.T) {
	loader := patch003Hunk(t, "src/llama-model-loader.cpp")
	if !strings.Contains(loader, "+        if (!flex_cpu_buft && park_copies && !files.empty() && !use_mmap) {") ||
		strings.Contains(loader, "+        if (!flex_cpu_buft && park_copies && !(flags & TENSOR_DUPLICATED)") {
		t.Fatal("patch 003: the park copies leave the duplicated weights out")
	}
	if !strings.Contains(patch003Hunk(t, "src/llama-model.cpp"), "has no park copy") {
		t.Fatal("patch 003: no load warning for a GPU weight outside the park groups")
	}
	kfd := patch003Hunk(t, "ggml/src/ggml-vulkan/ggml-vulkan-kfd.cpp")
	for _, s := range []string{"+            if (errno != EBUSY) {", "+            st.shared_vm = true;", "GGML_VK_KFD_COMPUTE_PROFILE"} {
		if !strings.Contains(kfd, s) {
			t.Fatalf("patch 003: the KFD queue does not use the shared VM (%q missing)", s)
		}
	}
}

// with the zones the unpark brings back the park groups and the K/V of the device layers first, and the flex layers by the
// zone rule within the measured budget, not the layout before the park (decision 130)
func TestDualbufPatchUnparkWithinBudget(t *testing.T) {
	ctx := patch003Hunk(t, "src/llama-context.cpp")
	for _, s := range []string{
		"+        by_budget = zones_kv_init > 0 && !model.flex_order().empty();",
		"+        ok = model.park_move(true, &w_bytes, park_from_file, !by_budget) && !park_test_fail(\"weights\");",
		"+        const int n_back = zones_put_back();",
		"flex steps back %d of %d",
	} {
		if !strings.Contains(ctx, s) {
			t.Fatalf("patch 003: the unpark does not follow the budget (%q missing)", s)
		}
	}
	if !strings.Contains(patch003Hunk(t, "src/llama-model.cpp"), "+            if (!flex_back && !fl.park_only) {") {
		t.Fatal("patch 003: park_move brings the flex layers back on an unpark by the budget")
	}
	if !strings.Contains(patch003Hunk(t, "src/llama-kv-cache.cpp"), "!(stay_host && stay_host(layers[ikv].il))") {
		t.Fatal("patch 003: the K/V of a flex layer still off goes back to the device")
	}
}

// DECISIONS 131: the HIP VMM path by the runtime version, the hang guard of a ROCr without rocm-systems#9821, loud fallbacks
func TestDualbufPatchVmmRocm10Path(t *testing.T) {
	cu := patch003Hunk(t, "ggml/src/ggml-cuda/ggml-cuda.cu")
	for _, s := range []string{
		"+static constexpr int GGML_CUDA_HIP_VMM_TIMELINE = 71400000; // HIP_VERSION of 7.14",
		"+    (void) hipRuntimeGetVersion(&rt.hip_version);",
		"+        rt.hang = drm_old && rt.gate == 0;",
		"+    bool per_chunk = !rt.rocm10;",
		"+    if (rt.rocm10 && (uintptr_t) base % align != 0) {",
		"+        (void) ggml_cuda_vmm_runtime_get(id);",
		"no growable (VMM) buffer: %s; the K/V grows by copy",
	} {
		if !strings.Contains(cu, s) {
			t.Fatalf("patch 003: the HIP VMM path by the runtime version is missing (%q)", s)
		}
	}
	if !strings.Contains(patch003Hunk(t, "src/llama-kv-cache.cpp"), "cannot grow in place, it grows by copy: %s") {
		t.Fatal("patch 003: a K/V that grows by copy is not a WARN")
	}
}

// DECISIONS 132: the placement check and the split profile after an unpark, the put-back within the measured free memory
func TestDualbufPatchUnparkPlacementCheck(t *testing.T) {
	ctx := patch003Hunk(t, "src/llama-context.cpp")
	for _, s := range []string{
		"placement check %s: OK: %s",
		"the scheduler still has its host copy as the offload source",
		"the runtime places its data outside the device memory",
		"the previous graph was built before the last placement change",
		"zones: the steps took %.0f MiB more device memory than booked",
		"placement_check(\"after the unpark\");",
	} {
		if !strings.Contains(ctx, s) {
			t.Fatalf("patch 003: the placement check after an unpark is missing (%q)", s)
		}
	}
	be := patch003Hunk(t, "ggml/src/ggml-backend.cpp")
	for _, s := range []string{
		"profile: %d splits, %d nodes, %.2f ms (each split synchronously)",
		"weight reads of a device split from a host buffer",
	} {
		if !strings.Contains(be, s) {
			t.Fatalf("patch 003: the split profile is missing (%q)", s)
		}
	}
	if !strings.Contains(patch003Hunk(t, "ggml/src/ggml-cuda/ggml-cuda.cu"), "\"ggml_backend_dev_ptr_on_device\"") {
		t.Fatal("patch 003: the HIP/CUDA pointer query is missing")
	}
}

// DECISIONS 133/134: the state check compares the runtime state after an unpark with the one after the load; the GPU
// self-check warns about work still queued and an oversubscribed KFD runlist; no backend renewal at the unpark
func TestDualbufPatchStateCheckAndRunlist(t *testing.T) {
	ctx := patch003Hunk(t, "src/llama-context.cpp")
	if strings.Contains(ctx, "LLAMA_PARK_RENEW_BACKEND") || strings.Contains(ctx, "backend_renew") {
		t.Fatal("patch 003: the backend renewal at the unpark is back (DECISIONS 134 took it out)")
	}
	for _, s := range []string{
		"void llama_context::park_gpu_check()",
		"the KFD runlist of the GPU is oversubscribed",
		"num_cp_queues",
		"GPU_MAX_HW_QUEUES",
		"state_check(\"after the unpark\", false, false);",
		"LLAMA_PARK_WATCH",
		"state %s (%s) against the load: %s",
		"pp_power_profile_mode",
		"/sys/class/kfd/kfd/proc/",
	} {
		if !strings.Contains(ctx, s) {
			t.Fatalf("patch 003: the state check or the GPU self-check is missing (%q)", s)
		}
	}
	cu := patch003Hunk(t, "ggml/src/ggml-cuda/ggml-cuda.cu")
	for _, s := range []string{"\"ggml_backend_get_state\"", "n_graph_capture=%lld", "counters.pool_flush++", "pending_streams=%d"} {
		if !strings.Contains(cu, s) {
			t.Fatalf("patch 003: the HIP/CUDA runtime state is missing (%q)", s)
		}
	}
	if !strings.Contains(patch003Hunk(t, "src/llama-park-state.h"), "llama_state_runlist(") {
		t.Fatal("patch 003: the state helpers are missing")
	}
}

// DECISIONS 135 (fork 57): the unpark and the move are all or nothing, the K/V of a park/unpark/move has no copy fallback,
// the device memory is logged after the load; the server parses the zones line it relies on
func TestDualbufPatchAllOrNothing(t *testing.T) {
	ctx := patch003Hunk(t, "src/llama-context.cpp")
	for _, s := range []string{
		"size_t llama_context::move_need() const",
		"the unpark failed: %s; rolled back: the model stays parked",
		"rolled back: the model is on %s again",
		"const char * llama_move_device_error(const llama_context * ctx)",
		"zones_log_state(\"loaded\");",
		"LLAMA_PARK_TEST_FAIL",
	} {
		if !strings.Contains(ctx, s) {
			t.Fatalf("patch 003: the all-or-nothing unpark/move is missing (%q)", s)
		}
	}
	kv := patch003Hunk(t, "src/llama-kv-cache.cpp")
	for _, s := range []string{"const bool atomic = !relayout_target.empty();", "no copy fallback for a park, unpark, move or flex move", "prepared[ikv] = prepare(ikv);"} {
		if !strings.Contains(kv, s) {
			t.Fatalf("patch 003: the all-or-nothing K/V relayout is missing (%q)", s)
		}
	}
	if !strings.Contains(patch003Hunk(t, "tools/server/server-context.cpp"), "llama_move_device_error(ctx_tgt)") {
		t.Fatal("patch 003: the /move answer does not give the reason")
	}
	s := &llamaServerRunner{}
	line := []byte("llama_context: zones_log_state: zones_state (loaded): weights GPU 8801 MiB (51%), CPU 8400 MiB; flex 0/0 layers on the GPU; KV 4096 cells (0 used, 114 MiB on the device); device free: booked -, driver 1200, sysfs 1250 MiB (budget - MiB, margin 512 MiB)\n")
	if !s.parseZonesStateLocked(line) || s.dualbufZones.weights != 8801<<20 || s.dualbufZones.kv != 114<<20 {
		t.Fatalf("the zones line after the load: %+v", s.dualbufZones)
	}
}

// DECISIONS 134: a ROCm runner gets one hardware queue unless the model's or the server's env sets the cap
func TestDualbufROCmQueueCap(t *testing.T) {
	rocm := []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "ROCm"}}}
	vk := []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "Vulkan"}}}
	t.Setenv(dualbufHWQueuesEnv, "")
	os.Unsetenv(dualbufHWQueuesEnv)

	env := map[string]string{}
	dualbufROCmQueueCap("m", vk, env)
	if _, ok := env[dualbufHWQueuesEnv]; ok {
		t.Fatal("a Vulkan runner got the HIP queue cap")
	}
	dualbufROCmQueueCap("m", append(slices.Clone(vk), rocm...), env)
	if env[dualbufHWQueuesEnv] != "1" {
		t.Fatalf("ROCm runner: %q, want 1", env[dualbufHWQueuesEnv])
	}
	env = map[string]string{dualbufHWQueuesEnv: "2"}
	dualbufROCmQueueCap("m", rocm, env)
	if env[dualbufHWQueuesEnv] != "2" {
		t.Fatalf("the model's cap changed: %q", env[dualbufHWQueuesEnv])
	}
	t.Setenv(dualbufHWQueuesEnv, "4")
	env = map[string]string{}
	dualbufROCmQueueCap("m", rocm, env)
	if _, ok := env[dualbufHWQueuesEnv]; ok {
		t.Fatal("the server's cap was overridden")
	}
}

// the device memory of a runner: the kernel's count of the process where it is larger than the logged figure (the groups a
// model put on the device after its load), on its device and on the other GPUs of its list; the logged figure without it
// (DECISIONS 135)
func TestDualbufVRAMMeasured(t *testing.T) {
	old := dualbufProcessVRAM
	t.Cleanup(func() { dualbufProcessVRAM = old })
	rocm := ml.DeviceInfo{DeviceID: ml.DeviceID{ID: "0", Library: "ROCm"}, Name: "ROCm0", PCIID: "0000:aa:00.0", TotalMemory: 10 << 30}
	vk := ml.DeviceInfo{DeviceID: ml.DeviceID{ID: "1", Library: "Vulkan"}, Name: "Vulkan0", PCIID: "0000:bb:00.0", TotalMemory: 2 << 30}
	s := &llamaServerRunner{gpus: []ml.DeviceInfo{rocm}, vramByDevice: map[string]uint64{"ROCm0": 1329 << 20}, memTotal: 20 << 30, memGPU: 1329 << 20}
	s.launch.config.ExtraDevices = []ml.DeviceInfo{vk}
	measured := map[string]uint64{"0000:aa:00.0": 8801 << 20, "0000:bb:00.0": 157 << 20}
	dualbufProcessVRAM = func(pid int, pci string) (uint64, string, bool) {
		v, ok := measured[pci]
		return v, "test", ok
	}
	if got := s.VRAMByGPU(rocm.DeviceID); got != 8801<<20 {
		t.Fatalf("its device: %d MiB", got>>20)
	}
	if got := s.VRAMByGPU(vk.DeviceID); got != 157<<20 {
		t.Fatalf("the other GPU of its list: %d MiB", got>>20)
	}
	if infos := s.GetDeviceInfos(t.Context()); len(infos) != 1 || infos[0].FreeMemory != 10<<30-8801<<20 {
		t.Fatalf("free memory %+v", infos)
	}
	if total, vram := s.MemorySize(); vram != (8801+157)<<20 || total != 20<<30+(8801-1329+157)<<20 {
		t.Fatalf("memory size total %d MiB vram %d MiB", total>>20, vram>>20)
	}
	// the logged figure is larger: it stays
	measured["0000:aa:00.0"] = 100 << 20
	if got := s.VRAMByGPU(rocm.DeviceID); got != 1329<<20 {
		t.Fatalf("logged figure larger: %d MiB", got>>20)
	}
	// no kernel count: the logged figure
	delete(measured, "0000:aa:00.0")
	delete(measured, "0000:bb:00.0")
	if got := s.VRAMByGPU(rocm.DeviceID); got != 1329<<20 {
		t.Fatalf("no kernel count: %d MiB", got>>20)
	}
	if total, vram := s.MemorySize(); vram != 1329<<20 || total != 20<<30 {
		t.Fatalf("no kernel count: total %d MiB vram %d MiB", total>>20, vram>>20)
	}
}

// DECISIONS 136 (fork 58): every layer's K/V grows in place (a whole flex layer its own VMM arena, a host K/V a
// reservation for the max size), flex_move goes through relayout, a layer that cannot grow in place gets a WARN
func TestDualbufPatchKVGrowsInPlace(t *testing.T) {
	kv := patch003Hunk(t, "src/llama-kv-cache.cpp")
	for _, s := range []string{
		"key_of[ikv] = { buft_of[ikv], is_flex(ikv) ? ikv : SIZE_MAX };",
		"ggml_backend_cpu_buffer_reserve(max_bytes)",
		"relayout_targets_only = true;",
		"cannot grow in place, it grows by copy: %s",
		"growth in place: %zu/%zu layers",
	} {
		if !strings.Contains(kv, s) {
			t.Fatalf("patch 003: the in-place K/V growth is missing (%q)", s)
		}
	}
}

// the park puts the K/V into one host area of exactly the used cells, fresh from the OS and prefaulted alongside the copy, the unpark
// restores the size, and the relayout alloc time comes by step (DECISIONS 137)
func TestDualbufPatchParkArea(t *testing.T) {
	kv := patch003Hunk(t, "src/llama-kv-cache.cpp")
	for _, s := range []string{
		"area_buf.reset(area_ctx ? ggml_backend_cpu_buffer_reserve(size) : nullptr);",
		"n = std::min(n, std::max(used_cells(), std::min<uint32_t>(n, 256)));",
		"n = std::max(park_n, n);",
		"prefault.wait(vd.data, ggml_nbytes(&vd));",
		"%zu parked in one host area of %.0f MiB",
		"copy waiting for the prefault",
		"ggml_backend_vmm_times",
	} {
		if !strings.Contains(kv, s) {
			t.Fatalf("patch 003: the park area is missing (%q)", s)
		}
	}
	if !strings.Contains(kv, "no clear: the commit zeroed every new mapping of the section") {
		t.Fatal("patch 003: a committed VMM section is zeroed twice")
	}
	for _, s := range []string{"ggml_backend_cpu_buffer_reserve(size_t size)", "MADV_HUGEPAGE"} {
		if !strings.Contains(patch003Hunk(t, "ggml/src/ggml-backend.cpp"), s) {
			t.Fatalf("patch 003: the host area from the OS is missing (%q)", s)
		}
	}
	if !strings.Contains(patch003Hunk(t, "ggml/src/ggml-cuda/ggml-cuda.cu"), "GGML_CUDA_VMM_T(CREATE, cuMemCreate(&handle, chunk, &prop, 0))") {
		t.Fatal("patch 003: the VMM call times are missing")
	}
}

// DECISIONS 138 (llama.cpp DECISIONS 60): the relayout log shows how many copies a park went in and the kernel's memory counters
// around them, MADV_HUGEPAGE only on request, and a host reservation's growth zeroes only the rows it held before
func TestDualbufPatchParkCopyLog(t *testing.T) {
	kv := patch003Hunk(t, "src/llama-kv-cache.cpp")
	for _, s := range []string{
		"MiB copied in %zu copies; layers:",
		"copies (%zu into host memory) of %.2f-%.2f MiB",
		"using kv_vmstat = llama_vmstat;",
		"zero_end = std::min(new_bytes, std::max(written, old_bytes));",
		"MiB of new rows fresh, not zeroed",
	} {
		if !strings.Contains(kv, s) {
			t.Fatalf("patch 003: the park copy log or the fresh-row growth is missing (%q)", s)
		}
	}
	// the kernel's memory counters are shared with the recurrent state's park since DECISIONS 142 (llama_vmstat)
	if !strings.Contains(patch003Hunk(t, "src/llama-memory.cpp"), "/proc/vmstat") {
		t.Fatal("patch 003: the kernel's memory counters (/proc/vmstat) are missing")
	}
	if !strings.Contains(patch003Hunk(t, "ggml/src/ggml-backend.cpp"), "GGML_CPU_RESERVE_HUGEPAGE") {
		t.Fatal("patch 003: MADV_HUGEPAGE is not opt-in")
	}
}

// DECISIONS 139 (llama.cpp DECISIONS 61): after a park and an unpark the log shows what the runner holds on its GPU, by the
// driver (DRM fdinfo, its KFD entry found by the pasid) and by the backend's hold ledger
func TestDualbufPatchGpuHoldLog(t *testing.T) {
	ctx := patch003Hunk(t, "src/llama-context.cpp")
	for _, s := range []string{
		`gpu_hold_log("after the park");`,
		`gpu_hold_log("after the unpark");`,
		`"ggml_backend_get_hold"`,
		`"/pasid"`,
	} {
		if !strings.Contains(ctx, s) {
			t.Fatalf("patch 003: the GPU hold log is missing (%q)", s)
		}
	}
	cu := patch003Hunk(t, "ggml/src/ggml-cuda/ggml-cuda.cu")
	for _, s := range []string{"ggml_backend_cuda_get_hold", "/proc/self/fdinfo/", "GGML_CUDA_HOLD_FIRST"} {
		if !strings.Contains(cu, s) {
			t.Fatalf("patch 003: the hold ledger is missing (%q)", s)
		}
	}
}

// DECISIONS 140: the projector parks in place with the model (no reload from the file), the model's park does not go
// without it; an off-device weight in a CPU buffer (CPU_REPACK) is no placement problem
func TestDualbufPatchMtmdPark(t *testing.T) {
	srv := patch003Hunk(t, "tools/server/server-context.cpp")
	for _, s := range []string{
		"mtmd_park(mctx, to_park, &mm_bytes)",
		"in place (no reload)",
		"mtmd_park(mctx, !to_park, nullptr)",
		"loaded again from the file",
	} {
		if !strings.Contains(srv, s) {
			t.Fatalf("patch 003: the projector park is missing in the server (%q)", s)
		}
	}
	for file, want := range map[string]string{
		"tools/mtmd/mtmd.cpp":   "int32_t mtmd_park(mtmd_context * ctx, bool park, size_t * bytes_moved)",
		"tools/mtmd/clip.cpp":   "bool clip_park(clip_ctx * ctx, bool park, size_t * bytes_moved)",
		"src/llama-context.cpp": "ggml_backend_dev_type(wdev) != GGML_BACKEND_DEVICE_TYPE_CPU",
	} {
		if !strings.Contains(patch003Hunk(t, file), want) {
			t.Fatalf("patch 003: %s is missing %q", file, want)
		}
	}
}

// DECISIONS 141: a hybrid model's recurrent state parks with the K/V, the GPU backends release their runtime state at the
// park (graph instances, pools, BLAS handles), the hold log breaks the buffers down (the recurrent state's park goes through
// the general buffer park since DECISIONS 142)
func TestDualbufPatchParkRuntime(t *testing.T) {
	for file, wants := range map[string][]string{
		"src/llama-memory-recurrent.cpp":  {"bool llama_memory_recurrent::park_rs(bool to_park, size_t * bytes, llama_memory_bufs::park_stats * st)", "ctxs_bufs.park(to_park, &s)"},
		"src/llama-memory.cpp":            {"bool llama_memory_bufs::park(bool to_park, park_stats * st)", "ggml_backend_cpu_buffer_reserve"},
		"src/llama-context.cpp":           {"ok = rs->park_rs(to_park, &b, &ps);", `"ggml_backend_release"`, "park_rebuild_log();", "not the model's (with VMM)"},
		"ggml/src/ggml-cuda/ggml-cuda.cu": {"static int ggml_backend_cuda_release(", `"GGML_CUDA_GRAPH_MAX_INSTANCES"`, "buf_weights_mib=", "rb_inst_us="},
		"ggml/src/ggml-cuda/common.cuh":   {"void graph_limit(const void * keep, int64_t time_now)"},
	} {
		hunk := patch003Hunk(t, file)
		for _, s := range wants {
			if !strings.Contains(hunk, s) {
				t.Fatalf("patch 003: %s is missing %q", file, s)
			}
		}
	}
}

// DECISIONS 142: the park handles every device buffer of the runner: all contexts of the model (an MTP draft context parks with
// its target, all or nothing), any memory buffer through the general buffer park, the parked scheduler on the host backends
// only, and a leftover check after the park (the graph instance limit is on again since DECISIONS 143)
func TestDualbufPatchParkWholeRunner(t *testing.T) {
	for file, wants := range map[string][]string{
		"src/llama-context.cpp": {
			"bool llama_context::park_own(bool to_park, std::string & err) {",
			"for (llama_context * c : model.ctx_list()) {",
			"ok = others_move(err);",
			"others_back(); // after the weights: their parked schedulers plan on the host",
			"int llama_context::park_leftover_check(const char * when) {",
			"nothing of this process is left on %s",
			"still holds a buffer of this process: %s, %s, %.2f MiB",
			"if (parked && !moe_cache) {",
			"if (!parked && (ubatch.n_tokens < 32 || full_offload)) {",
			"const uint64_t model_epoch = model.placement_epoch();",
			"model.ctx_register(this);",
			"recurrent state %.2f MiB in %.1f ms (%s %.1f, copies %.1f)",
		},
		"src/llama-model.cpp":             {"void llama_model::ctx_register(llama_context * ctx) const {", "placement_changed(); // every context builds its next graph again"},
		"src/llama-memory.cpp":            {"bool llama_memory_bufs::park(bool to_park, park_stats * st) {", "ggml_backend_buffer_set_label(buf.get(), name);"},
		"src/llama-kv-cache.cpp":          {"if (!attn_rot_bufs.park(to_host)) {"},
		"ggml/src/ggml-backend.cpp":       {"void ggml_backend_buffer_visit_live(", "const char * ggml_backend_buffer_owner_scope(const char * owner) {"},
		"tools/server/server-context.cpp": {"llama_park_available(ctx_dft)"},
		"tests/test-park-all.cpp":         {"nothing of this process is left on"},
	} {
		hunk := patch003Hunk(t, file)
		for _, s := range wants {
			if !strings.Contains(hunk, s) {
				t.Fatalf("patch 003: %s is missing %q", file, s)
			}
		}
	}
	b, err := os.ReadFile(filepath.Join("..", "llama", "compat", "003-dual-buffer.patch"))
	if err != nil {
		t.Fatal(err)
	}
	header := string(b)
	if i := strings.Index(header, "\ndiff --git"); i > 0 {
		header = header[:i]
	}
	if !strings.Contains(header, "dual-buffer 27d20e870") {
		t.Fatal("patch 003: the header does not name the fork commit 27d20e870")
	}
}

// DECISIONS 145: the cold load times are logged (only logging): per buffer (allocation, file read, set, upload wait), the
// common init phases and the server's load_model
func TestDualbufPatchLoadTiming(t *testing.T) {
	for file, wants := range map[string][]string{
		"src/llama-model-loader.cpp": {"tm.t_read_us += t_since(t0);", "tm.t_wait_us += t_since(t0);", "tm.t_set_us += t_since(t0);"},
		"src/llama-model.cpp":        {"load timing: %-12s", "load timing: placement and tensors", "load timing: load_tensors"},
		"common/common.cpp":          {"load timing: fit %.2f s, model %.2f s, context %.2f s, warmup %.2f s"},
		"tools/server/server.cpp":    {"load timing: load_model"},
	} {
		hunk := patch003Hunk(t, file)
		for _, s := range wants {
			if !strings.Contains(hunk, s) {
				t.Fatalf("patch 003: %s is missing %q", file, s)
			}
		}
	}
}

// DECISIONS 147: the MoE expert usage is counted and logged with LLAMA_MOE_STATS=1 only (the router's choice of every layer,
// per phase, a summary at the end of a request); without it no eval callback is set
func TestDualbufPatchMoEStats(t *testing.T) {
	for file, wants := range map[string][]string{
		"src/llama-context.cpp":           {`getenv("LLAMA_MOE_STATS")`, `"ffn_moe_topk-"`, "return ctx->moe_stats_user_cb(t, ask, ctx->moe_stats_user_ud);", "return !ask;"},
		"src/llama-moe-stats.h":           {"llama_moe_top_share", "on the top 10/20/30% of the run before it"},
		"tools/server/server-context.cpp": {"llama_moe_stats_report(ctx_tgt,"},
		"include/llama.h":                 {"LLAMA_API void llama_moe_stats_report(struct llama_context * ctx, const char * label);"},
	} {
		hunk := patch003Hunk(t, file)
		for _, s := range wants {
			if !strings.Contains(hunk, s) {
				t.Fatalf("patch 003: %s is missing %q", file, s)
			}
		}
	}
}

// DECISIONS 149: the MoE expert trace (fork DECISIONS 70) with LLAMA_MOE_TRACE=<file> only: the raw counts per request and
// phase and the expert placement as JSON lines, the server reports at the end of a request, the warmup on a line of its own,
// the fit probes write nothing; DECISIONS 150: the generation also in windows of LLAMA_MOE_TRACE_WINDOW tokens (fork DECISIONS 71)
func TestDualbufPatchMoETrace(t *testing.T) {
	for file, wants := range map[string][]string{
		"src/llama-context.cpp":           {`getenv("LLAMA_MOE_TRACE")`, "!model.no_alloc()", "if (moe_stats_on || moe_trace_fd >= 0) {", `moe_trace_placement("load");`, `ctx->moe_trace_placement(park ? "park" : "unpark");`, `moe_trace_placement(parked ? "parked" : "change");`, "O_APPEND", `getenv("LLAMA_MOE_TRACE_WINDOW")`, "moe_trace_window_close();"},
		"src/llama-moe-trace.h":           {`"{\"type\":\"placement\",\"v\":1,\"t\":"`, `"{\"type\":\"phase\",\"v\":1,\"t\":"`, `\"sel\":[`, `"{\"type\":\"window\",\"v\":1,\"t\":"`},
		"tools/server/server-context.cpp": {"llama_moe_trace_report(ctx_tgt, id, task ? task->id : -1);", "llama_moe_stats_report(ctx_tgt,"},
		"common/common.cpp":               {"llama_moe_trace_report(lctx, -1, -1);"},
		"include/llama.h":                 {"LLAMA_API void llama_moe_trace_report(struct llama_context * ctx, int32_t slot, int32_t task);"},
		"tests/test-moe-trace.cpp":        {"sum == lt * k", "ref == got", "the windows add up to the phase line", `"LLAMA_MOE_TRACE_WINDOW", win`},
	} {
		hunk := patch003Hunk(t, file)
		for _, s := range wants {
			if !strings.Contains(hunk, s) {
				t.Fatalf("patch 003: %s is missing %q", file, s)
			}
		}
	}
}

// DECISIONS 151: the expert cache (fork DECISIONS 72): the experts of a MoE model in host memory, the most used ones in per-layer
// device banks sized by the zone budget; in generation the cached experts on the device and the others on the CPU at the same
// time (a scheduler overlap); decaying counters per window, async swaps, the statistics per model; released by the park
func TestDualbufPatchExpertCache(t *testing.T) {
	for file, wants := range map[string][]string{
		"src/llama-expert-cache.cpp": {`getenv("LLAMA_EXPERT_CACHE")`, `ec_env("LLAMA_EXPERT_CACHE_WINDOW")`, `ec_env("LLAMA_EXPERT_CACHE_DIR")`,
			"ggml_backend_event_wait(copy_backend, ev_compute);", "llama_ec::choose_swaps(", `".expert-stats"`, "llama_ec::keep_order(L.c, cached_flags(L))"},
		"src/llama-expert-policy.h": {"inline std::vector<int> allocate(", "inline bool stats_read(", "inline void decay_add("},
		"src/llama-graph.cpp": {"auto experts_sum = [&](", "ggml_backend_sched_split_before(sched, moe_out);", `"ffn_moe_cpu_"`, `"ffn_moe_dev_"`,
			"ec->onehot", "ecache->warn_once(il, why);"},
		"ggml/src/ggml-backend.cpp": {"void ggml_backend_sched_set_overlap(", "ggml_backend_sched_reads_none(&splits[split_id + 1], split)",
			"sched->split_before->count(node)"},
		"src/llama-context.cpp": {"ecache_init();", "bool llama_context::zones_take(int64_t want) {", `ecache->save("park");`,
			"ggml_backend_sched_set_overlap(sched.get(), ecache != nullptr, false);", "lctx->ecache->copy_experts(backend, src, dst, e, last)",
			`moe_trace_placement("cache");`},
		"common/common.cpp":               {"common_expert_cache_placement(params, mparams);", "llm_ffn_exps_cpu_override();"},
		"include/llama.h":                 {"LLAMA_API void llama_expert_cache_report(struct llama_context * ctx, int32_t slot, int32_t task);"},
		"tools/server/server-context.cpp": {"llama_expert_cache_report(ctx_tgt, id, task ? task->id : -1);"},
		"src/llama-moe-trace.h":           {`\"expert_cache\":{\"bytes\":`, `\"cache\":`},
		"tests/test-expert-cache.cpp":     {"every expert cached is within the GPU's own difference", "the statistics loaded", "the cache shrank"},
		"tests/CMakeLists.txt":            {"llama_build_and_test(test-expert-cache.cpp LABEL behavior)"},
	} {
		hunk := patch003Hunk(t, file)
		for _, s := range wants {
			if !strings.Contains(hunk, s) {
				t.Fatalf("patch 003: %s is missing %q", file, s)
			}
		}
	}
}

// DECISIONS 152: the expert cache fixes (fork DECISIONS 73): the device side one expert per row (no duplicate slot per token),
// a free slot after the banks, incremental resizes with hysteresis, one wait per layer on the mixed path, every request timed
func TestDualbufPatchExpertCacheFixes(t *testing.T) {
	for file, wants := range map[string][]string{
		"src/llama-graph.cpp":         {"auto mm_id = [&](ggml_tensor * w, ggml_tensor * x, ggml_tensor * w_s) -> ggml_tensor * {", `ids_dev, ids, nullptr, w_dev, "ffn_moe_dev_", true);`},
		"src/llama-expert-cache.cpp":  {"tail  = std::max(tail, (size_t) s->nb[2]);", "llama_ec::adjust(vals, eb, lbytes, cur, target", `ec_env("LLAMA_EXPERT_CACHE_STEP_MIB")`, "the CPU side skipped in"},
		"src/llama-expert-policy.h":   {"inline std::vector<int> adjust(", "inline std::vector<int> keep_order("},
		"src/llama-context.cpp":       {"zones_ecache_keep", "if (!fills && room < 2*step) {", "size_t llama_expert_cache_resize(llama_context * ctx, size_t bytes) {"},
		"ggml/src/ggml-backend.cpp":   {"static void ggml_backend_sched_copy_inputs_cpu(", "sched->h2d_pending[split_backend_id] = true;"},
		"tests/test-expert-cache.cpp": {"the cache resized between requests", "adjust, shrink by 4"},
	} {
		hunk := patch003Hunk(t, file)
		for _, s := range wants {
			if !strings.Contains(hunk, s) {
				t.Fatalf("patch 003: %s is missing %q", file, s)
			}
		}
	}
}

// DECISIONS 153: the CPU side of a mixed layer skipped when every selection is cached, the counts on the device, a fully
// cached layer on the device only, the time of a token split by split, the prompt's large batches on the mixed path
func TestDualbufPatchExpertCacheSkip(t *testing.T) {
	for file, wants := range map[string][]string{
		"ggml/src/ggml-backend.cpp": {"void ggml_backend_sched_set_skip_callback(", "sched->callback_skip(&split->graph, sched->callback_skip_user_data)",
			"bd.dev_us += tb2 - tb1;"},
		"src/llama-context.cpp": {"bool llama_context::sched_skip_cpu(ggml_cgraph * graph, void * user_data) {", "if (feeds.size() != in_split.size()) {",
			"ecache->set_breakdown(bd, wall);", `getenv("LLAMA_EXPERT_CACHE_CPU_THREADS")`},
		"src/llama-graph.cpp": {`cb(out_cpu, "ffn_moe_cpu_out", il);`, "cnt = ggml_cpy(ctx0, ggml_add(ctx0, ec->cnt, cs), ec->cnt);",
			"moe_out = device_side();"},
		"src/llama-expert-cache.cpp": {"void read_counts() {", "bool update_prefill() {", "a token, every split on its own:",
			`ec_env("LLAMA_EXPERT_CACHE_PREFILL_MIN_HIT")`, `ec_env("LLAMA_EXPERT_CACHE_OVERLAP")`},
		"tests/test-expert-cache.cpp": {"the share of the skipped CPU sides", "the prompt's large batches on the mixed path", "counts %g selections"},
	} {
		hunk := patch003Hunk(t, file)
		for _, s := range wants {
			if !strings.Contains(hunk, s) {
				t.Fatalf("patch 003: %s is missing %q", file, s)
			}
		}
	}
}

// DECISIONS 154: the stream path of the generation (the host exchange ops, the helper thread), the prompt's old path from the
// banks (mul_mat_id with -1 on CUDA/HIP), the small compute buffer in generation, the token's ops without the cache
func TestDualbufPatchExpertCacheStream(t *testing.T) {
	for file, wants := range map[string][]string{
		"ggml/include/ggml.h": {"GGML_OP_HOST_SEND,", "struct ggml_host_xchg {", "GGML_API void ggml_mul_mat_id_set_skips(struct ggml_tensor * a);"},
		"ggml/src/ggml-cuda/hostx.cu": {"static __global__ void k_host_wait(const hx_recv_args a) {", "k_host_wait<<<1, 32, 0, ctx.stream()>>>(a);",
			"__builtin_amdgcn_s_sleep(127);", "hipHostMallocCoherent", "GGML_HOST_XCHG_TIMEOUT_MS"},
		"ggml/src/ggml-cuda/mmq.cu":       {"const bool skips = ggml_mul_mat_id_get_skips(dst);"},
		"ggml/src/ggml-cuda/ggml-cuda.cu": {"ggml_backend_get_op_counts", "ggml_backend_host_xchg_alloc", "case GGML_OP_HOST_RECV:"},
		"ggml/src/ggml-cuda/add-id.cu":    {"if (i11 < 0) {"},
		"src/llama-expert-cache.cpp": {"void helper_main() {", `ec_env("LLAMA_EXPERT_CACHE_EXEC")`, `ec_env("LLAMA_EXPERT_CACHE_PROMPT_BANKS")`,
			"generation on the %s path"},
		"src/llama-graph.cpp": {"ggml_host_send(ctx0, x_c, ids_cpu, w_c, n_cpu, &ec->xsend);", "ggml_backend_sched_split_before(sched, t);"},
		"src/llama-context.cpp": {"void llama_context::ecache_compute_mode(uint32_t n_tokens) {", `"LLAMA_EXPERT_CACHE_GEN_BUFFER"`,
			"the prompt's op offload:", "ecache->stream_begin(res->ec_stream, cparams.n_threads);"},
		"tests/test-expert-cache.cpp": {"the prompt's old path from the banks", "the split path (the default)"},
	} {
		hunk := patch003Hunk(t, file)
		for _, s := range wants {
			if !strings.Contains(hunk, s) {
				t.Fatalf("patch 003: %s is missing %q", file, s)
			}
		}
	}
}

// DECISIONS 155 (fork DECISIONS 76): the helper's own thread pool, the split path the default, the cache's VRAM reserve, the
// device tables after a resize, a prompt's shrink by whole layers
func TestDualbufPatchExpertCacheReserve(t *testing.T) {
	for file, wants := range map[string][]string{
		"src/llama-expert-cache.h": {"bool        stream    = false;", "size_t      reserve_bytes = 0;", "bool whole = false"},
		"src/llama-expert-cache.cpp": {`ec_env("LLAMA_EXPERT_CACHE_RESERVE_MIB")`, `p.stream   = strcmp(v, "stream") == 0;`, `"ggml_threadpool_new"`,
			"pool_set(hcpu, np);", "L.h_slot_neg[e] < 0", "dropped whole", "left free for other users of"},
		"src/llama-context.cpp": {"ecache->resize((size_t) target, why, ecache_prompt);", "the reserve for the device's other users",
			"zones_headroom - zones_ecache_keep - (int64_t) ecache->reserve()"},
		"tests/test-expert-cache.cpp": {"(a pool of its own)", "layers dropped whole, 0 MiB uploaded"},
	} {
		hunk := patch003Hunk(t, file)
		for _, s := range wants {
			if !strings.Contains(hunk, s) {
				t.Fatalf("patch 003: %s is missing %q", file, s)
			}
		}
	}
}

// DECISIONS 156 (fork DECISIONS 77): the prompt's staging area (the uncached experts once per ubatch on the copy stream, the
// scheduler's split callback), the prompt in one ubatch, the op profile (every op timed by events on CUDA/HIP), llama-bench
// with the expert cache
func TestDualbufPatchPromptStageAndProfile(t *testing.T) {
	for file, wants := range map[string][]string{
		"src/llama-expert-cache.cpp": {`ec_env("LLAMA_EXPERT_CACHE_PROMPT_STAGE")`, "the prompt's staging area: %d slots of",
			"ggml_backend_event_wait(copy_backend, s_ev_free[s]);", "ggml_backend_event_wait(dev_backend, s_ev_up[",
			"each uncached one uploaded once per", "no id readback"},
		"src/llama-graph.cpp": {`"ffn_moe_stage_"`, "res->ec_stage.push_back(il);"},
		"src/llama-context.cpp": {"ggml_backend_sched_set_split_callback(sched.get(), ecache ? sched_split_stage : nullptr, this);",
			"ecache_stage_step(n_tokens_all);", `getenv("LLAMA_OP_PROFILE")`, "op_profile: %s (%u tokens)",
			"the prompt's staging area freed"},
		"ggml/src/ggml-backend.cpp": {"sched->callback_split(split_backend, &split->graph, split_id, sched->callback_split_user_data);",
			"ggml_backend_sched_compute_op_timed", `"ggml_backend_op_timing_get"`},
		"ggml/src/ggml-cuda/ggml-cuda.cu":   {"ggml_cuda_op_timing_event", "cudaEventElapsedTime(&ms", `"ggml_backend_op_timing_set"`},
		"ggml/src/ggml-cuda/vendors/hip.h":  {"#define cudaEventCreate hipEventCreate", "#define cudaEventElapsedTime hipEventElapsedTime"},
		"common/common.cpp":                 {"common_expert_cache_prompt_batch(params, cparams);"},
		"tools/llama-bench/llama-bench.cpp": {`getenv("LLAMA_BENCH_EXPERT_CACHE")`, "mparams.dual_buffer           = true;"},
		"tests/test-expert-cache.cpp":       {"static void test_stage(", "op_profile: a prompt batch (48 tokens):"},
	} {
		hunk := patch003Hunk(t, file)
		for _, s := range wants {
			if !strings.Contains(hunk, s) {
				t.Fatalf("patch 003: %s is missing %q", file, s)
			}
		}
	}
}

// DECISIONS 157 (fork DECISIONS 78): llama-bench shows the cache's and the op profile's lines without -v, the runtime
// temporaries in the zones' budget, the prompt in one ubatch while the device memory allows
func TestDualbufPatchPromptUbatchAndTemporaries(t *testing.T) {
	for file, wants := range map[string][]string{
		"src/llama-context.cpp": {"void llama_context::ecache_prompt_ubatch(uint32_t n_tokens) {", `getenv("LLAMA_EXPERT_CACHE_PROMPT_UBATCH")`,
			`getenv("LLAMA_EXPERT_CACHE_PROMPT_ADAPT")`, "the prompt of %u tokens in ubatches of %u tokens", `"ggml_backend_dev_pool_memory"`,
			"LLAMA_RT_RESERVE_MIB", "mctx = memory->init_batch(*balloc, ub_split(), embd_all);", "the runtime temporaries: the pools hold"},
		"ggml/src/ggml-cuda/ggml-cuda.cu":   {"ggml_cuda_pool_dev_add(device, (int64_t) look_ahead_size);", "ggml_backend_cuda_dev_pool_memory"},
		"tools/llama-bench/llama-bench.cpp": {`strstr(text, "op_profile:")`, "llama_expert_cache_report(ctx, idx, run);"},
		"tests/test-expert-cache.cpp":       {"static void test_prompt_ubatch(", "; no room for 768: "},
	} {
		hunk := patch003Hunk(t, file)
		for _, s := range wants {
			if !strings.Contains(hunk, s) {
				t.Fatalf("patch 003: %s is missing %q", file, s)
			}
		}
	}
}

// DECISIONS 158 (fork DECISIONS 79): a batch starts only with the budget at zero or above, the runtime temporaries within
// their booking, a prompt in one batch in llama-server with the expert cache
func TestDualbufPatchZonesAdmit(t *testing.T) {
	for file, wants := range map[string][]string{
		"src/llama-context.cpp": {"bool llama_context::zones_admit(uint32_t n_tokens) {", "if (!zones_admit(n_tokens_all)) {",
			"starts with the budget at %.0f MiB: %s%s%s", "the batch is not run", `"ggml_backend_pool_reserve"`,
			`"ggml_backend_pool_trim"`, "- (int64_t) zones_vram_margin - rt_pending() - comp_pending();"},
		"ggml/src/ggml-cuda/ggml-cuda.cu": {"ggml_cuda_pool_dev_overflow(device, arena_map.over, arena_map.size);", "static size_t ggml_backend_cuda_pool_trim("},
		"tools/server/server-context.cpp": {"llama_expert_cache_active(ctx_tgt)", "const int checkpoint_offsets[] = {ec_whole ? 4 : 4 + n_ubatch, 4};"},
		"include/llama.h":                 {"LLAMA_API bool   llama_expert_cache_active(const struct llama_context * ctx);"},
		"tests/test-expert-cache.cpp":     {`set_env("LLAMA_ZONES_HEADROOM_MIB", "-8");`, "a batch of 600 tokens starts with the budget at "},
	} {
		hunk := patch003Hunk(t, file)
		for _, s := range wants {
			if !strings.Contains(hunk, s) {
				t.Fatalf("patch 003: %s is missing %q", file, s)
			}
		}
	}
}

// DECISIONS 159 (fork DECISIONS 80): the admission books every device allocation of a batch before it is made; the runtime
// temporaries bounded per node by the backend and served from an arena reserved before the batch; a failed fit keeps the
// dynamic KV
func TestDualbufPatchArenaAdmission(t *testing.T) {
	for file, wants := range map[string][]string{
		"src/llama-context.cpp": {
			"bool llama_context::rt_reserve() {", "bool llama_context::ub_plan(uint32_t ub) {", `"ggml_backend_dev_op_pool_bytes"`,
			`"ggml_backend_dev_pool_overflow"`, "an arena of %.0f MiB reserved before the batch for the largest op",
			"zones_headroom -= rt_pending() + comp_pending();", "room -= (int64_t) ecache->reserve();",
			"ggml_backend_sched_split_graph(sched.get(), gf);",
		},
		"ggml/src/ggml-cuda/ggml-cuda.cu": {
			"static size_t ggml_cuda_op_pool_bound(int device, const ggml_tensor * t) {",
			"static bool ggml_backend_cuda_pool_reserve(ggml_backend_t backend, size_t bytes) {",
			"bool reserve(size_t bytes) override {", "if (void * p = arena_alloc(size, actual_size)) {",
		},
		"ggml/src/ggml-cuda/fattn-common.cuh": {"GGML_CUDA_FATTN_TMP_MAX/std::max<size_t>(per, 1)"},
		"ggml/src/ggml-cuda/pool-arena.h":     {"struct ggml_pool_arena {"},
		"common/common.cpp":                   {"auto zones: the fit failed: the placement as given, the dynamic KV only"},
		"tests/test-expert-cache.cpp":         {"static void test_pool_arena() {", `set_env("LLAMA_RT_TEST_KIB_PER_TOKEN", k.kib);`},
	} {
		hunk := patch003Hunk(t, file)
		for _, s := range wants {
			if !strings.Contains(hunk, s) {
				t.Fatalf("patch 003: %s is missing %q", file, s)
			}
		}
	}
	// the pool's limit that only logged is gone
	if strings.Contains(patch003Hunk(t, "ggml/src/ggml-cuda/ggml-cuda.cu"), "+    if (strcmp(name, \"ggml_backend_dev_pool_limit\") == 0) {") {
		t.Fatal("patch 003: the pool limit proc is still there")
	}
}

// DECISIONS 160 (fork DECISIONS 81) and 161 (fork 82): the dropped layers restored first, a layer's uploads queued, only the
// arena pending; one rule for every allocation that follows the ubatch (the memory's part through llama_memory_i, the SWA
// K/V grown under the booking and trimmed back, the prompt's cache take by the bytes uploaded), the two fixed limits of 160
// gone, the rule tested on a plain, a SWA and a recurrent memory
func TestDualbufPatchAgainstBase(t *testing.T) {
	for file, wants := range map[string][]string{
		"src/llama-context.cpp": {
			"return std::max<int64_t>(0, (int64_t) rt_arena - (int64_t) rt_arena_now);",
			"bool llama_context::ub_cost_of(uint32_t n_tokens, ub_cost & c, std::string * op) {",
			"bool llama_context::ub_mem_grow(uint32_t n_tokens) {", "void llama_context::ub_mem_trim() {",
			"const int64_t up = n_ub_of(n)*(unc + b) + b;",
		},
		"src/llama-memory.h":          {"virtual size_t ubatch_need(uint32_t n_tokens) const { (void) n_tokens; return 0; }"},
		"src/llama-kv-cache-iswa.cpp": {"size_t llama_kv_cache_iswa::ubatch_need(uint32_t n_tokens) const {", "kv_swa->prune_masked("},
		"src/llama-memory-hybrid.cpp": {"return mem_attn->ubatch_held() + mem_recr->ubatch_held();"},
		"src/llama-expert-cache.cpp": {
			"bool restore_dropped(F lbytes, const std::vector<int> & cur, size_t target, std::vector<int> & nk) {",
			"ggml_backend_tensor_set_async(dev_backend, nbank[i],", "ggml_backend_tensor_copy_async(dev_backend, dev_backend, &tv_src, &tv_dst);",
		},
		"tests/test-expert-cache.cpp": {
			"no cache, fixed part 256 MiB, budget 64 MiB", "static void test_ubatch_rule(const std::string & dir) {",
			"{ ARCH_LLAMA,     \"the whole-context K/V\" },", "{ ARCH_ISWA,      \"the K/V with a SWA part\" },",
			"{ ARCH_RECURRENT, \"the recurrent state and a K/V\" },",
		},
	} {
		hunk := patch003Hunk(t, file)
		for _, s := range wants {
			if !strings.Contains(hunk, s) {
				t.Fatalf("patch 003: %s is missing %q", file, s)
			}
		}
	}
	// the fixed limits are gone (no env of their own)
	ctx := patch003Hunk(t, "src/llama-context.cpp")
	for _, s := range []string{"LLAMA_EXPERT_CACHE_PROMPT_SWA", "LLAMA_EXPERT_CACHE_PROMPT_TAKE", "memory_ubatch_max", "ec_prompt_cache0"} {
		if strings.Contains(ctx, s) {
			t.Fatalf("patch 003: %s is still there", s)
		}
	}
}

// DECISIONS 162 (fork 83): a growth of the expert cache uploads in the background (a layer cached once its uploads are done,
// the CPU side until then), the admission's last step is the margin, the cache's own placement runs no fit
func TestDualbufPatchBackgroundRefill(t *testing.T) {
	for file, wants := range map[string][]string{
		"src/llama-expert-cache.cpp": {
			"void bg_start(std::vector<bg_layer> && jobs) {", "bool bg_poll() {", "LLAMA_EXPERT_CACHE_BG_UPLOAD",
			"uploading in the background (%zu layers, their experts on the CPU side until done)",
			"expert cache: the background upload done: %zu layers",
		},
		"src/llama-graph.cpp":         {"const bool    all    = ec->full;", "const bool    all    = ecp->full;"},
		"src/llama-context.cpp":       {"if (ecache && !ecache->released() && ecache->bg_step()) {", "the margin gives %.0f MiB (of %.0f MiB the fit target keeps free"},
		"common/common.cpp":           {"if (ec_placed && count_overrides_until_null(params.tensor_buft_overrides) == 1) {", "the rest on the devices as given (no fit)"},
		"tests/test-expert-cache.cpp": {"static void test_bg_upload(const std::string & path) {", "no cache, budget -8 MiB, margin %zu MiB: %s; %s"},
	} {
		hunk := patch003Hunk(t, file)
		for _, s := range wants {
			if !strings.Contains(hunk, s) {
				t.Fatalf("patch 003: %s is missing %q", file, s)
			}
		}
	}
}

// DECISIONS 151: the runner gets a directory for the expert statistics next to the models, unless one is set
func TestDualbufExpertCacheEnv(t *testing.T) {
	models := t.TempDir()
	t.Setenv("OLLAMA_MODELS", models)
	t.Setenv(llamaExpertCacheDirEnv, "")
	os.Unsetenv(llamaExpertCacheDirEnv)

	want := filepath.Join(models, "expert-stats")
	got := dualbufExpertCacheEnv(map[string]string{"A": "1"})
	if got[llamaExpertCacheDirEnv] != want || got["A"] != "1" {
		t.Fatalf("the statistics directory: got %v, want %s", got, want)
	}
	if st, err := os.Stat(want); err != nil || !st.IsDir() {
		t.Fatalf("the statistics directory was not made: %v", err)
	}
	if got := dualbufExpertCacheEnv(map[string]string{llamaExpertCacheDirEnv: "given"}); got[llamaExpertCacheDirEnv] != "given" {
		t.Fatalf("a given directory changed: %v", got)
	}
	t.Setenv(llamaExpertCacheDirEnv, "inherited")
	if got := dualbufExpertCacheEnv(nil); got[llamaExpertCacheDirEnv] != "" {
		t.Fatalf("an inherited directory is overridden: %v", got)
	}
}

// DECISIONS 148:the cold load reads every weight from the file once (fork DECISIONS 69): its other instances are made from
// memory (the repack and the copies on worker threads, the uploads from the host instance), the host buffers are allocated in
// the background; LLAMA_LOAD_ONCE=0 gives the old load. Patch 005 hooks the compat layer's load ops into it.
func TestDualbufPatchLoadOnce(t *testing.T) {
	for file, wants := range map[string][]string{
		"src/llama-model-loader.cpp": {
			"bool llama_model_loader::load_all_data_once(",
			"bool llama_model_loader::load_data_override(ggml_tensor * t, size_t offs) {",
			"if (!load_data_override(t, first.offs)) {",
			`getenv("LLAMA_LOAD_THREADS")`,
		},
		"src/llama-load-plan.h":     {"inline std::vector<llama_load_group> llama_load_plan_make(", "llama_load_plan_order("},
		"src/llama-model.cpp":       {`getenv("LLAMA_LOAD_ONCE")`, "ml.load_all_data_once(", "load: single read:", "from memory by type", "bg.start();", "ggml_backend_alloc_ctx_tensors_from_buft_cb(it.ctx, it.buft, on_part, &ud)"},
		"ggml/src/ggml-backend.cpp": {"ggml_backend_buffer_t ggml_backend_buft_alloc_buffer_n_cb(", "cb(cb_ud, buffer, item.first, item.last);"},
		"tests/test-alloc.cpp":      {"test_buft_alloc_buffer_n_cb_parts"},
		"tests/test-load-once.cpp":  {"the loaded weights differ from the old load"},
		"tests/test-load-plan.cpp":  {"the order"},
	} {
		hunk := patch003Hunk(t, file)
		for _, s := range wants {
			if !strings.Contains(hunk, s) {
				t.Fatalf("patch 003: %s is missing %q", file, s)
			}
		}
	}
	b, err := os.ReadFile(filepath.Join("..", "llama", "compat", "005-load-once-compat.patch"))
	if err != nil {
		t.Fatal(err)
	}
	p := strings.ReplaceAll(string(b), "\r\n", "\n")
	for _, s := range []string{
		"diff --git a/src/llama-model-loader.cpp b/src/llama-model-loader.cpp",
		"+    return llama_ollama_compat::maybe_load_text_tensor(this, t, offs);",
		"-    return false;",
	} {
		if !strings.Contains(p, s) {
			t.Fatalf("patch 005 is missing %q", s)
		}
	}
}

// DECISIONS 143: the graph instance limit is on by default (256), its eviction waits for the whole device first (the page fault
// of 09dcf19 came with the eviction without that wait; with it the A/B run on the NAS had none)
func TestDualbufPatchGraphLimitOn(t *testing.T) {
	for file, wants := range map[string][]string{
		"ggml/src/ggml-cuda/ggml-cuda.cu": {`return env != nullptr ? std::max(0, atoi(env)) : 256;`},
		"ggml/src/ggml-cuda/common.cuh":   {"CUDA_CHECK(cudaDeviceSynchronize());", "default 256, 0: no limit"},
	} {
		hunk := patch003Hunk(t, file)
		for _, s := range wants {
			if !strings.Contains(hunk, s) {
				t.Fatalf("patch 003: %s is missing %q", file, s)
			}
		}
	}
}
