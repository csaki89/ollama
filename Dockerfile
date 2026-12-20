# vim: filetype=dockerfile

ARG FLAVOR=${TARGETARCH}

ARG ROCMVERSION=7.2.1
# dual-buffer fork: the ROCm of the image (rocm, rocm-vulkan); there is no almalinux dev image for ROCm 10
ARG ROCM10VERSION=10.2.0
ARG JETPACK5VERSION=r35.4.1
ARG JETPACK6VERSION=r36.4.0
ARG CMAKEVERSION=3.31.2
ARG NINJAVERSION=1.12.1
ARG VULKANVERSION=1.4.321.1

# Default empty stages for local MLX source overrides.
# Override with: docker build --build-context local-mlx=../mlx --build-context local-mlx-c=../mlx-c
FROM scratch AS local-mlx
FROM scratch AS local-mlx-c

FROM --platform=linux/amd64 rocm/dev-almalinux-8:${ROCMVERSION}-complete AS base-amd64
RUN dnf install -y yum-utils ccache gcc-toolset-13-gcc gcc-toolset-13-gcc-c++ gcc-toolset-13-binutils \
    && yum-config-manager --add-repo https://developer.download.nvidia.com/compute/cuda/repos/rhel8/x86_64/cuda-rhel8.repo
ENV PATH=/opt/rh/gcc-toolset-13/root/usr/bin:$PATH

FROM --platform=linux/arm64 almalinux:8 AS base-arm64
# install epel-release for ccache
RUN yum install -y yum-utils epel-release \
    && dnf install -y clang ccache git \
    && yum-config-manager --add-repo https://developer.download.nvidia.com/compute/cuda/repos/rhel8/sbsa/cuda-rhel8.repo
ENV CC=clang CXX=clang++

FROM base-${TARGETARCH} AS base
ARG CMAKEVERSION
ARG NINJAVERSION
RUN curl --retry 3 -fsSL https://github.com/Kitware/CMake/releases/download/v${CMAKEVERSION}/cmake-${CMAKEVERSION}-linux-$(uname -m).tar.gz -o /tmp/cmake.tar.gz \
    && tar xzf /tmp/cmake.tar.gz -C /usr/local --strip-components 1 \
    && rm /tmp/cmake.tar.gz
RUN dnf install -y unzip \
    && curl --retry 3 -fsSL -o /tmp/ninja.zip https://github.com/ninja-build/ninja/releases/download/v${NINJAVERSION}/ninja-linux$([ "$(uname -m)" = "aarch64" ] && echo "-aarch64").zip \
    && unzip /tmp/ninja.zip -d /usr/local/bin \
    && rm /tmp/ninja.zip
ENV CMAKE_GENERATOR=Ninja
ENV LDFLAGS=-s
# ccache 4 (the distro ccache 3.7 does not cache HIP sources); its directory is a cache mount, kept between CI builds
ARG CCACHEVERSION=4.10.2
RUN if [ "$(uname -m)" = "x86_64" ]; then \
        dnf install -y xz \
        && curl -fsSL https://github.com/ccache/ccache/releases/download/v${CCACHEVERSION}/ccache-${CCACHEVERSION}-linux-x86_64.tar.xz | tar xJ -C /tmp \
        && cp /tmp/ccache-${CCACHEVERSION}-linux-x86_64/ccache /usr/local/bin/ccache \
        && rm -rf /tmp/ccache-${CCACHEVERSION}-linux-x86_64; \
    fi
ENV CCACHE_DIR=/root/.ccache CCACHE_MAXSIZE=5G

#
# GPU toolchain stages — provide compilers for llama-server GPU builds
#

FROM base AS cpu-deps
RUN dnf install -y gcc-toolset-13-gcc gcc-toolset-13-gcc-c++
ENV PATH=/opt/rh/gcc-toolset-13/root/usr/bin:$PATH

FROM base AS cuda-12-deps
ARG CUDA12VERSION=12.8
RUN dnf install -y cuda-toolkit-${CUDA12VERSION//./-}
ENV PATH=/usr/local/cuda-12/bin:$PATH

FROM base AS cuda-13-deps
ARG CUDA13VERSION=13.0
RUN dnf install -y cuda-toolkit-${CUDA13VERSION//./-}
ENV PATH=/usr/local/cuda-13/bin:$PATH

FROM base AS rocm-7-deps
ENV PATH=/opt/rocm/llvm/bin:/opt/rocm/hcc/bin:/opt/rocm/hip/bin:/opt/rocm/bin:$PATH

FROM base AS vulkan-deps
ARG VULKANVERSION
RUN ln -s /usr/bin/python3 /usr/bin/python \
    && curl --retry 3 -fsSL https://sdk.lunarg.com/sdk/download/${VULKANVERSION}/linux/vulkansdk-linux-x86_64-${VULKANVERSION}.tar.xz -o /tmp/vulkansdk.tar.xz \
    && tar xvf /tmp/vulkansdk.tar.xz -C /tmp \
    && /tmp/${VULKANVERSION}/vulkansdk -j 8 vulkan-headers \
    && /tmp/${VULKANVERSION}/vulkansdk -j 8 spirv-headers \
    && /tmp/${VULKANVERSION}/vulkansdk -j 8 shaderc \
    && cp -r /tmp/${VULKANVERSION}/x86_64/include/* /usr/local/include/ \
    && cp -r /tmp/${VULKANVERSION}/x86_64/lib/* /usr/local/lib \
    && cp -r /tmp/${VULKANVERSION}/x86_64/share/* /usr/local/share/ \
    && cp -r /tmp/${VULKANVERSION}/x86_64/bin/* /usr/local/bin/ \
    && rm -rf /tmp/${VULKANVERSION} /tmp/vulkansdk.tar.xz
ENV VULKAN_SDK=/usr/local

#
# llama-server stages — rebuild when LLAMA_CPP_VERSION, llama/server/, llama/compat/, or cmake/ changes.
#
# CPU stage: llama-server + ggml-base + ggml-cpu variants → lib/ollama/
# GPU stages: GPU backend .so only → lib/ollama/<variant>/
#

FROM cpu-deps AS llama-server-cpu
# Optional extra CMake args (e.g. -DGGML_CPU_VARIANTS=haswell: one CPU variant, patch 004) and build targets
# (empty = all, e.g. "llama-server llama-quantize"). Used by the dual-buffer fork image.
ARG LLAMA_SERVER_CPU_CMAKE_ARGS=
ARG LLAMA_SERVER_CPU_TARGETS=
COPY LLAMA_CPP_VERSION .
COPY llama/server llama/server
COPY llama/compat llama/compat
COPY cmake cmake
RUN --mount=type=cache,target=/root/.ccache \
    cmake -S llama/server --preset cpu ${LLAMA_SERVER_CPU_CMAKE_ARGS} \
        && cmake --build build/llama-server-cpu ${LLAMA_SERVER_CPU_TARGETS:+--target $LLAMA_SERVER_CPU_TARGETS} -- -l $(nproc) \
        && cmake --install build/llama-server-cpu --component llama-server --strip \
        && for lib in \
            /usr/lib64/libgomp.so* \
            /usr/lib64/libomp.so* \
            /opt/rh/gcc-toolset-13/root/usr/lib64/libgomp.so* \
            /opt/rh/gcc-toolset-13/root/usr/lib64/libomp.so*; do \
                [ -e "$lib" ] && cp -a "$lib" dist/lib/ollama/ || true; \
            done \
        && (ccache -s || true) \
        && rm -rf build/llama-server-cpu

FROM scratch AS publish-llama-server-cpu
COPY --from=llama-server-cpu dist/lib/ollama /lib/ollama/

FROM cuda-12-deps AS llama-server-cuda_v12
COPY LLAMA_CPP_VERSION .
COPY llama/server llama/server
COPY llama/compat llama/compat
COPY cmake cmake
RUN --mount=type=cache,target=/root/.ccache \
    cmake -S llama/server --preset llama_cuda_v12_linux \
        && cmake --build build/llama-server-cuda_v12 -- -l $(nproc) \
        && cmake --install build/llama-server-cuda_v12 --component llama-server --strip

FROM scratch AS publish-llama-server-cuda_v12
COPY --from=llama-server-cuda_v12 dist/lib/ollama /lib/ollama/

FROM cuda-13-deps AS llama-server-cuda_v13
COPY LLAMA_CPP_VERSION .
COPY llama/server llama/server
COPY llama/compat llama/compat
COPY cmake cmake
RUN --mount=type=cache,target=/root/.ccache \
    cmake -S llama/server --preset llama_cuda_v13_linux \
        && cmake --build build/llama-server-cuda_v13 -- -l $(nproc) \
        && cmake --install build/llama-server-cuda_v13 --component llama-server --strip

FROM scratch AS publish-llama-server-cuda_v13
COPY --from=llama-server-cuda_v13 dist/lib/ollama /lib/ollama/

FROM rocm-7-deps AS llama-server-rocm_v7_2
# Optional extra CMake args (e.g. -DAMDGPU_TARGETS=gfx1030) and the GPU arch whose rocBLAS/hipBLASLt
# kernels are kept in the image (empty = keep everything). Used by the dual-buffer fork image.
ARG LLAMA_SERVER_ROCM_CMAKE_ARGS=
ARG ROCM_KEEP_ARCH=
# Optional build targets (empty = all; only ggml-hip is installed, ggml is needed by the VMM tests)
ARG LLAMA_SERVER_ROCM_TARGETS=
ENV CC=clang CXX=clang++ CXXFLAGS=--gcc-toolchain=/opt/rh/gcc-toolset-13/root/usr
COPY LLAMA_CPP_VERSION .
COPY llama/server llama/server
COPY llama/compat llama/compat
COPY cmake cmake
# VMM stress tests of the dual-buffer fork, runnable from the image: /usr/lib/ollama/dualbuf-test/vmm-stress.sh (a failed compile fails the build).
# One RUN with the build, so that the build tree is not kept in a layer.
COPY tools/dualbuf/vmm-stress.cpp tools/dualbuf/vmm-stress-impl.cpp tools/dualbuf/vmm-stress.sh tools/dualbuf/
RUN --mount=type=cache,target=/root/.ccache \
    set -e; \
    cmake -S llama/server --preset rocm_v7_2_linux ${LLAMA_SERVER_ROCM_CMAKE_ARGS}; \
    cmake --build build/llama-server-rocm_v7_2 ${LLAMA_SERVER_ROCM_TARGETS:+--target $LLAMA_SERVER_ROCM_TARGETS} -- -l $(nproc); \
    cmake --install build/llama-server-rocm_v7_2 --component llama-server --strip; \
    T=dist/lib/ollama/dualbuf-test; B=build/llama-server-rocm_v7_2; mkdir -p "$T"; \
    INC=$(dirname "$(find "$B" -path '*/ggml/include/ggml-backend.h' | head -1)"); \
    GGML=$(dirname "$(find "$B" -name libggml.so | head -1)"); \
    BASE=$(dirname "$(find "$B" -name libggml-base.so | head -1)"); \
    test -f "$INC/ggml-backend.h"; test -f "$GGML/libggml.so"; test -f "$BASE/libggml-base.so"; \
    hipcc -O2 $CXXFLAGS --offload-arch="${ROCM_KEEP_ARCH:-gfx1030}" -o "$T/vmm-stress" tools/dualbuf/vmm-stress.cpp; \
    clang++ -std=c++17 -O2 $CXXFLAGS -I"$INC" -o "$T/vmm-stress-impl" tools/dualbuf/vmm-stress-impl.cpp -L"$GGML" -L"$BASE" -lggml -lggml-base; \
    cp tools/dualbuf/vmm-stress.sh "$T/"; chmod +x "$T/vmm-stress.sh"; \
    ccache -s || true; \
    rm -rf "$B"
RUN rm -f dist/lib/ollama/rocm_v7_2/rocblas/library/*gfx90[06]*
RUN if [ -n "$ROCM_KEEP_ARCH" ]; then \
        for d in dist/lib/ollama/rocm_v7_2/rocblas/library dist/lib/ollama/rocm_v7_2/hipblaslt/library; do \
            if [ -d "$d" ]; then find "$d" -type f -name "*gfx*" ! -name "*${ROCM_KEEP_ARCH}*" -delete; fi; \
        done; \
    fi

FROM scratch AS publish-llama-server-rocm_v7_2
COPY --from=llama-server-rocm_v7_2 dist/lib/ollama /lib/ollama/

# dual-buffer fork: ROCm 10 (its runtime starts with an AMD card it does not support in the container and skips it; the
# per-node HSA_OVERRIDE_GFX_VERSION_<n> works, docs/DECISIONS.md 123). Built on the ubuntu 24.04 dev image, as the final stage.
FROM --platform=linux/amd64 rocm/dev-ubuntu-24.04:${ROCM10VERSION}-full AS rocm-10-deps
ARG CMAKEVERSION
ARG NINJAVERSION
ARG CCACHEVERSION=4.10.2
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl git unzip xz-utils \
    && rm -rf /var/lib/apt/lists/* \
    && curl --retry 3 -fsSL https://github.com/Kitware/CMake/releases/download/v${CMAKEVERSION}/cmake-${CMAKEVERSION}-linux-x86_64.tar.gz | tar xz -C /usr/local --strip-components 1 \
    && curl --retry 3 -fsSL -o /tmp/ninja.zip https://github.com/ninja-build/ninja/releases/download/v${NINJAVERSION}/ninja-linux.zip \
    && unzip /tmp/ninja.zip -d /usr/local/bin && rm /tmp/ninja.zip \
    && curl --retry 3 -fsSL https://github.com/ccache/ccache/releases/download/v${CCACHEVERSION}/ccache-${CCACHEVERSION}-linux-x86_64.tar.xz | tar xJ -C /tmp \
    && cp /tmp/ccache-${CCACHEVERSION}-linux-x86_64/ccache /usr/local/bin/ccache && rm -rf /tmp/ccache-${CCACHEVERSION}-linux-x86_64
ENV CMAKE_GENERATOR=Ninja LDFLAGS=-s CCACHE_DIR=/root/.ccache CCACHE_MAXSIZE=5G
ENV ROCM_PATH=/opt/rocm CMAKE_PREFIX_PATH=/opt/rocm
ENV PATH=/opt/rocm/llvm/bin:/opt/rocm/bin:$PATH

# dual-buffer fork: the ROCr of ROCm 10.2 waits in hipMemSetAccess for a VM timeline point that an amdgpu DRM interface before
# 3.64 never signals (ROCm/rocm-systems#9820: the VMM K/V and every HIP VMM mapping hang); the fix (#9821) is not in 10.2, so
# libhsa-runtime64 is built from the source of the 10.2 tag with that commit applied (docs/DECISIONS.md 131)
FROM rocm-10-deps AS rocr-10-fix
ARG ROCR10_SOURCE=43fa692e568e65a1fb84f2d1c74415b042839f10
ARG ROCR10_FIX=7db7f3ac60ad5c51f4443b72e0321d2e29159046
RUN apt-get update \
    && apt-get install -y --no-install-recommends g++ libdrm-dev libelf-dev libnuma-dev pkg-config python3 xxd \
    && rm -rf /var/lib/apt/lists/*
RUN set -e; \
    git init -q /rocr; cd /rocr; \
    git remote add origin https://github.com/ROCm/rocm-systems.git; \
    git sparse-checkout set --no-cone /projects/rocr-runtime/; \
    git fetch -q --depth 1 --filter=blob:none origin "$ROCR10_SOURCE"; \
    git checkout -q FETCH_HEAD; \
    git fetch -q --depth 2 --filter=blob:none origin "$ROCR10_FIX"; \
    git diff "$ROCR10_FIX~1" "$ROCR10_FIX" -- projects/rocr-runtime | git apply; \
    grep -q hsakmt_drm_supports_vm_timeline projects/rocr-runtime/libhsakmt/src/fmm.c; \
    cmake -S projects/rocr-runtime -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DCMAKE_INSTALL_PREFIX=/opt/rocr-fix \
        -DCMAKE_PREFIX_PATH="/opt/rocm;/opt/rocm/llvm;/opt/rocm/lib/llvm"; \
    cmake --build build -- -l $(nproc); \
    cmake --install build; \
    L=$(ls /opt/rocr-fix/lib*/libhsa-runtime64.so.1.* | head -1); ls -la "$L"; \
    nm -D --undefined-only "$L" | grep -w drmGetVersion; \
    rm -rf /rocr

FROM rocm-10-deps AS llama-server-rocm_v10
ARG LLAMA_SERVER_ROCM_CMAKE_ARGS=
ARG ROCM_KEEP_ARCH=
ARG LLAMA_SERVER_ROCM_TARGETS=
ENV CC=clang CXX=clang++
COPY LLAMA_CPP_VERSION .
COPY llama/server llama/server
COPY llama/compat llama/compat
COPY cmake cmake
COPY tools/dualbuf/vmm-stress.cpp tools/dualbuf/vmm-stress-impl.cpp tools/dualbuf/vmm-stress.sh tools/dualbuf/rocprofv3.sh tools/dualbuf/llama-bench.sh \
     tools/dualbuf/profile.sh tools/dualbuf/smoke-gpu.sh tools/dualbuf/rocprof-summary.py tools/dualbuf/
RUN --mount=type=cache,target=/root/.ccache \
    set -e; \
    cmake -S llama/server --preset rocm_v10_linux ${LLAMA_SERVER_ROCM_CMAKE_ARGS}; \
    cmake --build build/llama-server-rocm_v10 ${LLAMA_SERVER_ROCM_TARGETS:+--target $LLAMA_SERVER_ROCM_TARGETS} -- -l $(nproc); \
    cmake --install build/llama-server-rocm_v10 --component llama-server --strip; \
    test -f dist/lib/ollama/rocm_v10/libggml-hip.so; \
    T=dist/lib/ollama/dualbuf-test; B=build/llama-server-rocm_v10; mkdir -p "$T"; \
    INC=$(dirname "$(find "$B" -path '*/ggml/include/ggml-backend.h' | head -1)"); \
    GGML=$(dirname "$(find "$B" -name libggml.so | head -1)"); \
    BASE=$(dirname "$(find "$B" -name libggml-base.so | head -1)"); \
    test -f "$INC/ggml-backend.h"; test -f "$GGML/libggml.so"; test -f "$BASE/libggml-base.so"; \
    hipcc -O2 --offload-arch="${ROCM_KEEP_ARCH:-gfx1030}" -o "$T/vmm-stress" tools/dualbuf/vmm-stress.cpp; \
    clang++ -std=c++17 -O2 -I"$INC" -o "$T/vmm-stress-impl" tools/dualbuf/vmm-stress-impl.cpp -L"$GGML" -L"$BASE" -lggml -lggml-base; \
    cp tools/dualbuf/vmm-stress.sh "$T/"; chmod +x "$T/vmm-stress.sh"; \
    for f in rocprofv3.sh llama-bench.sh profile.sh smoke-gpu.sh rocprof-summary.py; do cp "tools/dualbuf/$f" "$T/"; chmod +x "$T/$f"; done; \
    ccache -s || true; \
    rm -rf "$B"
# dual-buffer fork: rocprofv3 (rocprofiler-sdk of this ROCm, found by its files: the ROCm 10 image is not a set of dpkg packages)
# under lib/ollama/rocprof in the ROCm layout (bin, lib, libexec, share, the python modules), with the libraries it needs that
# rocm_v10 does not have; run it with dualbuf-test/rocprofv3.sh
# A library the loader does not find on that path (the ROCm 10 root keeps its own system libraries under lib/rocm_sysdeps/lib,
# e.g. librocm_sysdeps_dw.so.1, found by RUNPATH there but not next to a copy) is looked up by name under the ROCm root and
# copied, until nothing is missing; the build stops if something still is (docs/DECISIONS.md 156)
RUN set -e; \
    P=$PWD/dist/lib/ollama/rocprof; D=$PWD/dist/lib/ollama/rocm_v10; mkdir -p "$P/lib"; \
    R=$(find -L /opt -path '*/bin/rocprofv3' -type f 2>/dev/null | head -1); \
    if [ -z "$R" ]; then echo "no rocprofv3 under /opt"; ls /opt; ls /opt/rocm/bin | head -100; exit 1; fi; \
    ROOT=$(dirname "$(dirname "$R")"); echo "rocprofv3: $R (root $ROOT)"; \
    cd "$ROOT"; \
    for f in $(find -L . -type f \( -path './bin/rocprofv3*' -o -path './bin/rocprofiler-sdk*' -o -path '*rocprofiler-sdk*' -o -path '*rocprofv3*' -o -path '*rocpd*' -o -path '*rocprofiler-register*' \) 2>/dev/null); do \
        r=${f#./}; \
        case "$r" in include/*|share/doc/*|*/cmake/*|*/samples/*|*/tests/*|*/test/*|*.a) continue ;; esac; \
        mkdir -p "$P/$(dirname "$r")"; cp -L "$f" "$P/$r"; \
    done; \
    cd - >/dev/null; \
    test -f "$P/bin/rocprofv3"; \
    for e in $(find "$P" -type f); do \
        head -c 4 "$e" | grep -q ELF || continue; \
        for dep in $(LD_LIBRARY_PATH="$P/lib:$D:$ROOT/lib" ldd "$e" 2>/dev/null | awk '/=> \// { print $3 }'); do \
            b=$(basename "$dep"); \
            case "$b" in libc.so*|libm.so*|libstdc++*|libgcc_s*|ld-linux*|libpthread*|libdl.so*|librt.so*) continue ;; esac; \
            case "$dep" in "$P"/*|"$D"/*) continue ;; esac; \
            [ -e "$P/lib/$b" ] || [ -e "$D/$b" ] || { cp -L "$dep" "$P/lib/$b"; echo "rocprof: added $b"; }; \
        done; \
    done; \
    for round in 1 2 3 4 5; do \
        miss=$(for e in $(find "$P" -type f ! -path '*/python3*' ! -path '*/share/*'); do head -c 4 "$e" | grep -q ELF || continue; \
            LD_LIBRARY_PATH="$P/lib:$D" ldd "$e" 2>/dev/null | awk '/not found/ { print $1 }'; done | sort -u); \
        [ -n "$miss" ] || break; \
        for b in $miss; do \
            src=$(find -L "$ROOT" /opt/rocm -name "$b" \( -type f -o -type l \) 2>/dev/null | head -1); \
            if [ -z "$src" ]; then echo "rocprof: $b not found under $ROOT"; continue; fi; \
            cp -L "$src" "$P/lib/$b"; echo "rocprof: added $b (from $src)"; \
        done; \
    done; \
    bad=0; for e in $(find "$P/bin" "$P/lib" "$P/libexec/rocprofiler-sdk" -type f ! -path '*/python3*' 2>/dev/null); do head -c 4 "$e" | grep -q ELF || continue; \
        if LD_LIBRARY_PATH="$P/lib:$D" ldd "$e" 2>/dev/null | grep -q "not found"; then \
            echo "rocprof: $e still misses:"; LD_LIBRARY_PATH="$P/lib:$D" ldd "$e" | grep "not found"; bad=1; fi; \
    done; test "$bad" = 0; \
    find "$P" -maxdepth 2 | head -40; du -sh "$P"
# the fixed libhsa-runtime64 (rocr-10-fix) in place of the shipped one; its libraries that are not there yet next to it
COPY --from=rocr-10-fix /opt/rocr-fix /opt/rocr-fix
RUN set -e; \
    D=dist/lib/ollama/rocm_v10; L=$(ls /opt/rocr-fix/lib*/libhsa-runtime64.so.1.* | head -1); \
    ls -la "$D"/libhsa-runtime64.so*; \
    n=0; for f in "$D"/libhsa-runtime64.so*; do if [ ! -L "$f" ]; then cp -f "$L" "$f"; n=$((n + 1)); fi; done; test "$n" -gt 0; \
    for dep in $(ldd "$L" | awk '/=> \// { print $3 }'); do \
        b=$(basename "$dep"); \
        case "$b" in libc.so*|libm.so*|libstdc++*|libgcc_s*|ld-linux*|libz.so*|libzstd*|libpthread*|libdl.so*|librt.so*) continue ;; esac; \
        [ -e "$D/$b" ] || { cp -L "$dep" "$D/$b"; echo "added $b"; }; \
    done; \
    LD_LIBRARY_PATH="$D" ldd "$D/libhsa-runtime64.so.1" | tee /tmp/ldd.txt; ! grep -q "not found" /tmp/ldd.txt; \
    rm -rf /opt/rocr-fix
RUN rm -f dist/lib/ollama/rocm_v10/rocblas/library/*gfx90[06]*
RUN if [ -n "$ROCM_KEEP_ARCH" ]; then \
        for d in dist/lib/ollama/rocm_v10/rocblas/library dist/lib/ollama/rocm_v10/hipblaslt/library; do \
            if [ -d "$d" ]; then find "$d" -type f -name "*gfx*" ! -name "*${ROCM_KEEP_ARCH}*" -delete; fi; \
        done; \
    fi

FROM vulkan-deps AS llama-server-vulkan
# Optional build targets (empty = all; only ggml-vulkan is installed). Used by the dual-buffer fork image.
ARG LLAMA_SERVER_VULKAN_TARGETS=
COPY LLAMA_CPP_VERSION .
COPY llama/server llama/server
COPY llama/compat llama/compat
COPY cmake cmake
RUN --mount=type=cache,target=/root/.ccache \
    cmake -S llama/server --preset vulkan \
        && cmake --build build/llama-server-vulkan ${LLAMA_SERVER_VULKAN_TARGETS:+--target $LLAMA_SERVER_VULKAN_TARGETS} -- -l $(nproc) \
        && cmake --install build/llama-server-vulkan --component llama-server --strip

FROM scratch AS publish-llama-server-vulkan
COPY --from=llama-server-vulkan dist/lib/ollama /lib/ollama/

#
# JetPack stages — self-contained with their own base images
#

FROM --platform=linux/arm64 nvcr.io/nvidia/l4t-jetpack:${JETPACK5VERSION} AS jetpack-5
ARG CMAKEVERSION
ARG NINJAVERSION
RUN apt-get update && apt-get install -y curl ccache git unzip \
    && curl --retry 3 -fsSL https://github.com/Kitware/CMake/releases/download/v${CMAKEVERSION}/cmake-${CMAKEVERSION}-linux-$(uname -m).tar.gz -o /tmp/cmake.tar.gz \
    && tar xzf /tmp/cmake.tar.gz -C /usr/local --strip-components 1 \
    && rm /tmp/cmake.tar.gz \
    && curl --retry 3 -fsSL -o /tmp/ninja.zip https://github.com/ninja-build/ninja/releases/download/v${NINJAVERSION}/ninja-linux-aarch64.zip \
    && unzip /tmp/ninja.zip -d /usr/local/bin \
    && rm /tmp/ninja.zip
ENV CMAKE_GENERATOR=Ninja
COPY LLAMA_CPP_VERSION .
COPY llama/server llama/server
COPY llama/compat llama/compat
COPY cmake cmake
RUN --mount=type=cache,target=/root/.ccache \
    cmake -S llama/server --preset llama_cuda_jetpack5 \
        && cmake --build build/llama-server-cuda_jetpack5 -- -l $(nproc) \
        && cmake --install build/llama-server-cuda_jetpack5 --component llama-server --strip

FROM scratch AS publish-llama-server-cuda_jetpack5
COPY --from=jetpack-5 dist/lib/ollama /lib/ollama/

FROM --platform=linux/arm64 nvcr.io/nvidia/l4t-jetpack:${JETPACK6VERSION} AS jetpack-6
ARG CMAKEVERSION
ARG NINJAVERSION
RUN apt-get update && apt-get install -y curl ccache git unzip \
    && curl --retry 3 -fsSL https://github.com/Kitware/CMake/releases/download/v${CMAKEVERSION}/cmake-${CMAKEVERSION}-linux-$(uname -m).tar.gz -o /tmp/cmake.tar.gz \
    && tar xzf /tmp/cmake.tar.gz -C /usr/local --strip-components 1 \
    && rm /tmp/cmake.tar.gz \
    && curl --retry 3 -fsSL -o /tmp/ninja.zip https://github.com/ninja-build/ninja/releases/download/v${NINJAVERSION}/ninja-linux-aarch64.zip \
    && unzip /tmp/ninja.zip -d /usr/local/bin \
    && rm /tmp/ninja.zip
ENV CMAKE_GENERATOR=Ninja
COPY LLAMA_CPP_VERSION .
COPY llama/server llama/server
COPY llama/compat llama/compat
COPY cmake cmake
RUN --mount=type=cache,target=/root/.ccache \
    cmake -S llama/server --preset llama_cuda_jetpack6 \
        && cmake --build build/llama-server-cuda_jetpack6 -- -l $(nproc) \
        && cmake --install build/llama-server-cuda_jetpack6 --component llama-server --strip

FROM scratch AS publish-llama-server-cuda_jetpack6
COPY --from=jetpack-6 dist/lib/ollama /lib/ollama/

#
# MLX stage
#

FROM base AS mlx
ARG CUDA13VERSION=13.0
ARG OLLAMA_MLX_BUILD_JOBS=
ARG OLLAMA_MLX_NVCC_THREADS=2
ARG MLX_CUDA_RAM_MB=
RUN dnf install -y cuda-toolkit-${CUDA13VERSION//./-} \
    && dnf install -y openblas-devel lapack-devel \
    && dnf install -y libcudnn9-cuda-13 libcudnn9-devel-cuda-13 \
    && dnf install -y libnccl libnccl-devel
ENV PATH=/usr/local/cuda-13/bin:$PATH
ENV BLAS_INCLUDE_DIRS=/usr/include/openblas
ENV LAPACK_INCLUDE_DIRS=/usr/include/openblas
ENV CGO_LDFLAGS="-L/usr/local/cuda-13/lib64 -L/usr/local/cuda-13/targets/x86_64-linux/lib/stubs"
WORKDIR /go/src/github.com/ollama/ollama
COPY CMakeLists.txt CMakePresets.json .
COPY cmake cmake
COPY mlx mlx
COPY mlxrunner/xgrammar/native mlxrunner/xgrammar/native
COPY go.mod go.sum .
COPY MLX_VERSION MLX_C_VERSION .
RUN curl --retry 3 -fsSL https://golang.org/dl/go$(awk '/^go/ { print $2 }' go.mod).linux-$(case $(uname -m) in x86_64) echo amd64 ;; aarch64) echo arm64 ;; esac).tar.gz -o /tmp/go.tar.gz \
    && tar xzf /tmp/go.tar.gz -C /usr/local \
    && rm /tmp/go.tar.gz
ENV PATH=/usr/local/go/bin:$PATH
RUN go mod download
RUN --mount=type=cache,target=/root/.ccache \
    --mount=type=bind,from=local-mlx,target=/tmp/local-mlx,rw \
    --mount=type=bind,from=local-mlx-c,target=/tmp/local-mlx-c,rw \
    if [ -f /tmp/local-mlx/CMakeLists.txt ]; then \
        export OLLAMA_MLX_SOURCE=/tmp/local-mlx; \
    fi \
    && if [ -f /tmp/local-mlx-c/CMakeLists.txt ]; then \
        export OLLAMA_MLX_C_SOURCE=/tmp/local-mlx-c; \
    fi \
    && cmake -S . -B build/mlx_cuda_v13 -DOLLAMA_MLX_BACKENDS=cuda_v13 -DBLAS_INCLUDE_DIRS=/usr/include/openblas -DLAPACK_INCLUDE_DIRS=/usr/include/openblas -DCMAKE_CUDA_FLAGS="-t ${OLLAMA_MLX_NVCC_THREADS}" ${MLX_CUDA_RAM_MB:+-DMLX_CUDA_RAM_MB=${MLX_CUDA_RAM_MB}} -DOLLAMA_PAYLOAD_INSTALL_PREFIX=/go/src/github.com/ollama/ollama/dist \
        && cmake --build build/mlx_cuda_v13 --target ollama-mlx-cuda_v13 -- -l $(nproc) ${OLLAMA_MLX_BUILD_JOBS:+-j ${OLLAMA_MLX_BUILD_JOBS}}

FROM scratch AS publish-mlx
COPY --from=mlx /go/src/github.com/ollama/ollama/dist/lib/ollama /lib/ollama/

#
# Go build
#

FROM base AS build
WORKDIR /go/src/github.com/ollama/ollama
COPY go.mod go.sum .
RUN curl --retry 3 -fsSL https://golang.org/dl/go$(awk '/^go/ { print $2 }' go.mod).linux-$(case $(uname -m) in x86_64) echo amd64 ;; aarch64) echo arm64 ;; esac).tar.gz -o /tmp/go.tar.gz \
    && tar xzf /tmp/go.tar.gz -C /usr/local \
    && rm /tmp/go.tar.gz
ENV PATH=/usr/local/go/bin:$PATH
RUN go mod download
COPY . .
ARG GOFLAGS="'-ldflags=-w -s'"
ENV CGO_ENABLED=1
ARG CGO_CFLAGS
ARG CGO_CXXFLAGS
ENV CGO_CFLAGS="${CGO_CFLAGS}"
ENV CGO_CXXFLAGS="${CGO_CXXFLAGS}"
RUN --mount=type=cache,target=/root/.cache/go-build \
    go build -trimpath -buildmode=pie -o /bin/ollama .
RUN --mount=type=cache,target=/root/.cache/go-build \
    cmake -S . -B build/go-license \
        -DOLLAMA_LLAMA_BACKENDS= \
        -DOLLAMA_MLX_BACKENDS= \
    && cmake --build build/go-license --target ollama-go-license

FROM scratch AS publish-go
COPY --from=build /bin/ollama /bin/ollama
COPY --from=build /go/src/github.com/ollama/ollama/build/go-license/lib/ollama/GO_LICENSE /lib/ollama/GO_LICENSE

#
# Assembly stages — combine llama-server variants + GPU runtime libs
#

FROM --platform=linux/amd64 scratch AS amd64
COPY --from=llama-server-cpu      dist/lib/ollama /lib/ollama/
COPY --from=llama-server-cuda_v12 dist/lib/ollama /lib/ollama/
COPY --from=llama-server-cuda_v13 dist/lib/ollama /lib/ollama/
COPY --from=llama-server-vulkan   dist/lib/ollama /lib/ollama/
COPY --from=mlx     /go/src/github.com/ollama/ollama/dist/lib/ollama /lib/ollama/

FROM --platform=linux/arm64 scratch AS arm64
COPY --from=llama-server-cpu dist/lib/ollama /lib/ollama/
COPY --from=llama-server-cuda_v12 dist/lib/ollama /lib/ollama/
COPY --from=llama-server-cuda_v13 dist/lib/ollama /lib/ollama/
COPY --from=jetpack-5 dist/lib/ollama/ /lib/ollama/
COPY --from=jetpack-6 dist/lib/ollama/ /lib/ollama/

FROM scratch AS rocm
COPY --from=llama-server-cpu  dist/lib/ollama /lib/ollama
COPY --from=llama-server-rocm_v10 dist/lib/ollama /lib/ollama

# dual-buffer fork: ROCm and Vulkan (e.g. a second, older AMD card that ROCm does not support)
FROM rocm AS rocm-vulkan
COPY --from=llama-server-vulkan dist/lib/ollama /lib/ollama

FROM --platform=linux/amd64 scratch AS amd64-archive
COPY --from=amd64 /lib/ollama /lib/ollama/
COPY --from=llama-server-rocm_v7_2 dist/lib/ollama /lib/ollama/

FROM --platform=linux/arm64 scratch AS arm64-archive
COPY --from=arm64 /lib/ollama /lib/ollama/

FROM ${TARGETARCH}-archive AS archive
COPY --from=build /bin/ollama /bin/ollama
COPY --from=build /go/src/github.com/ollama/ollama/build/go-license/lib/ollama/GO_LICENSE /lib/ollama/GO_LICENSE

FROM ${FLAVOR} AS image-archive
COPY --from=build /bin/ollama /bin/ollama
COPY --from=build /go/src/github.com/ollama/ollama/build/go-license/lib/ollama/GO_LICENSE /lib/ollama/GO_LICENSE

FROM ubuntu:24.04
ARG APT_MIRROR=http://archive.ubuntu.com/ubuntu
ARG APT_PORTS_MIRROR=http://ports.ubuntu.com/ubuntu-ports
# dual-buffer fork: extra packages of the final image (e.g. mesa-vulkan-drivers for RADV), empty upstream
ARG EXTRA_APT_PACKAGES=
RUN sed -i \
        -e "s|http://archive.ubuntu.com/ubuntu|$APT_MIRROR|g" \
        -e "s|http://ports.ubuntu.com/ubuntu-ports|$APT_PORTS_MIRROR|g" \
        /etc/apt/sources.list.d/ubuntu.sources \
    && apt-get update \
    && apt-get install -y ca-certificates libvulkan1 libopenblas0 ${EXTRA_APT_PACKAGES} \
    && sed -i \
        -e "s|$APT_MIRROR|http://archive.ubuntu.com/ubuntu|g" \
        -e "s|$APT_PORTS_MIRROR|http://ports.ubuntu.com/ubuntu-ports|g" \
        /etc/apt/sources.list.d/ubuntu.sources \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*
COPY --from=image-archive /bin /usr/bin
ENV PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
COPY --from=image-archive /lib/ollama /usr/lib/ollama
ENV LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility
ENV NVIDIA_VISIBLE_DEVICES=all
ENV OLLAMA_HOST=0.0.0.0:11434
EXPOSE 11434
ENTRYPOINT ["/bin/ollama"]
CMD ["serve"]
