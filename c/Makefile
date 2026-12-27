UNAME_S := $(shell uname -s)
MINGW    := $(findstring MINGW,$(UNAME_S))
MSYS     := $(findstring MSYS,$(UNAME_S))
IS_WIN   := $(MINGW)$(MSYS)

ifeq ($(UNAME_S),Darwin)
# --- macOS / Apple Silicon ---
# Apple clang non include il runtime OpenMP: se c'e' libomp di Homebrew lo usa
# (brew install libomp), altrimenti compila single-thread (i pragma omp sono ignorati).
# Niente -march: su arm64 NEON e' baseline (i kernel __ARM_NEON si attivano da soli).
CC      = clang
OMPDIR := $(shell brew --prefix libomp 2>/dev/null)
ifneq ($(OMPDIR),)
OMPC    = -Xclang -fopenmp -I$(OMPDIR)/include
OMPL    = -L$(OMPDIR)/lib -lomp
else
$(warning libomp not found: building single-threaded. For multithreading: brew install libomp)
OMPC    =
OMPL    =
endif
CFLAGS  = -O3 $(OMPC) -Wall -Wextra -Wno-unused-parameter -Wno-misleading-indentation -Wno-unused-function
LDFLAGS = -lm $(OMPL)
EXE     =
else ifneq ($(IS_WIN),)
# --- Windows 11 x86-64 (MinGW-w64 / MSYS2) ---
# GCC + libgomp + winpthreads: pthread, OpenMP, clock_gettime, opendir/readdir,
# AVX2 intrinsics — tutto gratis, nessun porting.
# ARCH default = x86-64-v3 (binario portabile con AVX2). Per max velocita'
# su QUESTA macchina: make ARCH=native
CC      = gcc
ARCH   ?= x86-64-v3
CFLAGS  = -D_FILE_OFFSET_BITS=64 -O3 -march=$(ARCH) -fopenmp -Wall -Wextra -Wno-unused-parameter -Wno-misleading-indentation -Wno-unused-function
LDFLAGS = -lm -fopenmp -static
EXE     = .exe
else
UNAME_M := $(shell uname -m)
ifneq (,$(filter ppc64le ppc64,$(UNAME_M)))
# --- Linux PowerPC (POWER8/POWER9/POWER10) ---
# PowerPC GCC uses -mcpu, not -march. ARCH=native works on gcc >= 4.7.
# The AVX2/NEON kernels fall back to the portable scalar C path
# (validated token-exact vs the transformers oracle on a POWER8 S824).
CC      = gcc
ARCH   ?= native
CFLAGS  = -O3 -mcpu=$(ARCH) -fopenmp -Wall -Wextra -Wno-unused-parameter -Wno-misleading-indentation -Wno-unused-function
LDFLAGS = -lm -fopenmp -ldl -pthread
EXE     =
else
# --- Linux x86-64 (percorso originale, invariato) ---
CC      = gcc
# ARCH=native -> ottimizzato per QUESTA macchina (default, piu' veloce).
# ARCH=x86-64-v3 -> binario PORTABILE su qualsiasi x86-64 moderno con AVX2 (per distribuire).
# ARCH=x86-64 -> massima compatibilita' (niente AVX2: usa il path scalare di fallback).
ARCH   ?= native
CFLAGS  = -O3 -march=$(ARCH) -fopenmp -Wall -Wextra -Wno-unused-parameter -Wno-misleading-indentation -Wno-unused-function
LDFLAGS = -lm -fopenmp -ldl -pthread
EXE     =
endif
endif

# CUDA=1 adds an opt-in backend for resident tensors. The default build remains
# pure C and keeps the original zero-dependency runtime.
CUDA      ?= 0
CUDA_HOME ?= /usr/local/cuda
NVCC      ?= $(CUDA_HOME)/bin/nvcc
CUDA_ARCH ?= native
NVCCFLAGS ?= -O3 -std=c++17 -arch=$(CUDA_ARCH) -Xcompiler=-Wall,-Wextra
PYTHON    ?= python3
VULKAN_AVAILABLE ?= $(shell printf '#include <vulkan/vulkan.h>\nint main(void){return 0;}\n' | $(CC) -x c - -lvulkan -o /dev/null >/dev/null 2>&1 && echo 1 || echo 0)
BACKEND_OBJ :=
BACKEND_OBJ += backend_runtime.o
TEST_BINS = tests/test_json$(EXE) tests/test_st$(EXE) tests/test_ergo_stream$(EXE) tests/test_ergo_littlebit$(EXE) tests/test_ergo_littlebit_file$(EXE) tests/test_tier$(EXE) tests/test_grammar$(EXE) tests/test_qwen35_moe$(EXE) tests/test_backend_npu$(EXE) tests/test_backend_runtime$(EXE) tests/test_backend_parallel$(EXE) tests/test_ergo_progress_status$(EXE)
ifeq ($(VULKAN_AVAILABLE),1)
TEST_BINS += tests/test_backend_vulkan$(EXE)
endif
NPU_BACKEND_CFLAGS =
NPU_BACKEND_TEST_OBJ = backend_npu.o
NPU_BACKEND_RUNTIME_TEST_OBJ =
ifeq ($(NPU),1)
NPU_BACKEND_RUNTIME_TEST_OBJ = backend_npu.o
endif
VULKAN_BACKEND_CFLAGS =
VULKAN_BACKEND_RUNTIME_TEST_OBJ =
ifeq ($(VULKAN),1)
ifeq ($(VULKAN_AVAILABLE),0)
$(error Vulkan headers/library are not available; install libvulkan-dev or rerun without VULKAN=1)
endif
VULKAN_BACKEND_RUNTIME_TEST_OBJ = backend_vulkan.o
endif
ifeq ($(CUDA),1)
ifeq ($(UNAME_S),Darwin)
$(error CUDA=1 is supported only on Linux)
endif
ifneq ($(IS_WIN),)
# GPU: stub only in Phase 1 (G0). G1 builds coli_cuda.dll with MSVC+nvcc.
$(error CUDA=1 on Windows requires G1: build coli_cuda.dll with MSVC+nvcc (see PORT_WINDOWS_PLAN.md §8))
endif
CFLAGS   += -DCOLI_CUDA
LDFLAGS  += -L$(CUDA_HOME)/lib64 -Wl,-rpath,$(CUDA_HOME)/lib64 -lcudart -lstdc++
BACKEND_OBJ  += backend_cuda.o
endif

# ROCM=1 builds the ROCm/HIP backend instead of CUDA.
# Requires ROCm ≥ 6.0 with hipcc at /opt/rocm/llvm/bin/hipcc (override via HIPCC).
# Targets AMD GPUs and AMD APUs (Strix Halo, Radeon 890M) with unified memory.
# The ROCm backend exports the same coli_cuda_* API as the CUDA backend, so
# glm.c is compiled with -DCOLI_CUDA -DCOLI_ROCM and uses the same code paths.
ROCM      ?= 0
ROCM_HOME ?= /opt/rocm
HIPCC     ?= $(or $(shell command -v hipcc 2>/dev/null),$(ROCM_HOME)/llvm/bin/hipcc)
ROCM_ARCH ?= native
HIPCCFLAGS ?= -O3 -std=c++17 -Wall -Wextra
ROCM_BACKEND_CFLAGS =
ifeq ($(ROCM),1)
ifeq ($(UNAME_S),Darwin)
$(error ROCM=1 is supported only on Linux)
endif
ifneq ($(IS_WIN),)
$(error ROCM=1 is not supported on Windows)
endif
ifneq ($(ROCM_ARCH),native)
HIPCCFLAGS += --offload-arch=$(ROCM_ARCH)
endif
CFLAGS   += -DCOLI_CUDA -DCOLI_ROCM
LDFLAGS  += -L$(ROCM_HOME)/lib -Wl,-rpath,$(ROCM_HOME)/lib -lamdhip64 -lstdc++
BACKEND_OBJ  += backend_rocm.o
ROCM_BACKEND_CFLAGS += \
	-Dcoli_cuda_init=coli_rocm_init \
	-Dcoli_cuda_shutdown=coli_rocm_shutdown \
	-Dcoli_cuda_device_count=coli_rocm_device_count \
	-Dcoli_cuda_device_at=coli_rocm_device_at \
	-Dcoli_cuda_mem_info=coli_rocm_mem_info \
	-Dcoli_cuda_stats=coli_rocm_stats \
	-Dcoli_cuda_tensor_upload=coli_rocm_tensor_upload \
	-Dcoli_cuda_matmul=coli_rocm_matmul \
	-Dcoli_cuda_tensor_free=coli_rocm_tensor_free \
	-Dcoli_cuda_tensor_bytes=coli_rocm_tensor_bytes \
	-Dcoli_cuda_tensor_device=coli_rocm_tensor_device
endif

# NPU=1 builds the NPU backend shim using the same ABI as the CUDA/ROCm/Vulkan
# backends while keeping a CPU reference path for portability.
NPU ?= 0
ifeq ($(NPU),1)
CFLAGS   += -DCOLI_ENABLE_NPU -DCOLI_NPU
BACKEND_OBJ  += backend_npu.o
NPU_BACKEND_CFLAGS += \
	-Dcoli_cuda_init=coli_npu_compat_init \
	-Dcoli_cuda_shutdown=coli_npu_compat_shutdown \
	-Dcoli_cuda_device_count=coli_npu_compat_device_count \
	-Dcoli_cuda_device_at=coli_npu_compat_device_at \
	-Dcoli_cuda_mem_info=coli_npu_compat_mem_info \
	-Dcoli_cuda_stats=coli_npu_compat_stats \
	-Dcoli_cuda_tensor_upload=coli_npu_compat_tensor_upload \
	-Dcoli_cuda_matmul=coli_npu_compat_matmul \
	-Dcoli_cuda_tensor_free=coli_npu_compat_tensor_free \
	-Dcoli_cuda_tensor_bytes=coli_npu_compat_tensor_bytes \
	-Dcoli_cuda_tensor_device=coli_npu_compat_tensor_device
endif

# VULKAN=1 builds the Vulkan backend shim, which exposes the same coli_cuda_*
# ABI while using a CPU reference path when no Vulkan runtime is present.
VULKAN ?= 0
ifeq ($(VULKAN),1)
ifeq ($(UNAME_S),Darwin)
$(error VULKAN=1 is supported only on Linux)
endif
ifneq ($(IS_WIN),)
$(error VULKAN=1 is not supported on Windows)
endif
CFLAGS   += -DCOLI_ENABLE_VULKAN -DCOLI_CUDA -DCOLI_VULKAN
LDFLAGS  += -ldl
BACKEND_OBJ  += backend_vulkan.o
VULKAN_BACKEND_CFLAGS += \
	-Dcoli_cuda_init=coli_vulkan_init \
	-Dcoli_cuda_shutdown=coli_vulkan_shutdown \
	-Dcoli_cuda_device_count=coli_vulkan_device_count \
	-Dcoli_cuda_device_at=coli_vulkan_device_at \
	-Dcoli_cuda_mem_info=coli_vulkan_mem_info \
	-Dcoli_cuda_stats=coli_vulkan_stats \
	-Dcoli_cuda_tensor_upload=coli_vulkan_tensor_upload \
	-Dcoli_cuda_matmul=coli_vulkan_matmul \
	-Dcoli_cuda_tensor_free=coli_vulkan_tensor_free \
	-Dcoli_cuda_tensor_bytes=coli_vulkan_tensor_bytes \
	-Dcoli_cuda_tensor_device=coli_vulkan_tensor_device
endif

all: glm$(EXE) qwen35_moe$(EXE)

# phony 'glm' → 'glm.exe' on Windows (so 'make glm' and 'coli build' work on every platform)
glm: glm$(EXE)
qwen35_moe_build: qwen35_moe$(EXE)

glm$(EXE): glm.c st.h json.h tok.h tok_unicode.h compat.h grammar.h $(BACKEND_OBJ)
	$(CC) $(CFLAGS) $(NPU_BACKEND_CFLAGS) $(ROCM_BACKEND_CFLAGS) $(VULKAN_BACKEND_CFLAGS) glm.c $(BACKEND_OBJ) -o glm$(EXE) $(LDFLAGS)

qwen35_moe$(EXE): qwen35_moe.c st.h json.h compat.h $(BACKEND_OBJ)
	$(CC) $(CFLAGS) $(NPU_BACKEND_CFLAGS) $(ROCM_BACKEND_CFLAGS) $(VULKAN_BACKEND_CFLAGS) qwen35_moe.c $(BACKEND_OBJ) -o qwen35_moe$(EXE) $(LDFLAGS)

ergo_stream_probe$(EXE): tools/ergo_stream_probe.c ergo_stream.h st.h json.h compat.h
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

backend_cuda.o: backend_cuda.cu backend_cuda.h
	@command -v $(NVCC) >/dev/null 2>&1 || { echo "nvcc not found: set CUDA_HOME or NVCC" >&2; exit 1; }
	$(NVCC) $(NVCCFLAGS) -c backend_cuda.cu -o $@

cuda-test: backend_cuda.cu backend_cuda.h tests/test_backend_cuda.cu
	@command -v $(NVCC) >/dev/null 2>&1 || { echo "nvcc not found: set CUDA_HOME or NVCC" >&2; exit 1; }
	$(NVCC) $(NVCCFLAGS) backend_cuda.cu tests/test_backend_cuda.cu -o backend_cuda_test$(EXE)
	./backend_cuda_test$(EXE)

backend_rocm.o: backend_rocm.hip backend_rocm.h
	@command -v $(HIPCC) >/dev/null 2>&1 || { echo "hipcc not found: install ROCm or set ROCM_HOME" >&2; exit 1; }
	$(HIPCC) $(HIPCCFLAGS) $(ROCM_BACKEND_CFLAGS) -c backend_rocm.hip -o $@

rocm-test: backend_rocm.hip backend_rocm.h tests/test_backend_rocm.hip
	@command -v $(HIPCC) >/dev/null 2>&1 || { echo "hipcc not found: install ROCm or set ROCM_HOME" >&2; exit 1; }
	$(HIPCC) $(HIPCCFLAGS) backend_rocm.hip tests/test_backend_rocm.hip -o backend_rocm_test$(EXE)
	./backend_rocm_test$(EXE)

# ROCm 10.2 HIP SDK isolated in the Strix Halo inference venv. The SDK's
# headers live in core; CPATH is set explicitly to avoid host ROCm 6.4 headers.
ERGO_ROCM10_VENV ?= $(HOME)/venvs/ergo-rocm102-gfx1151-20261213
ERGO_ROCM10_HIPCC ?= $(ERGO_ROCM10_VENV)/bin/hipcc
ERGO_ROCM10_DEVEL ?= $(ERGO_ROCM10_VENV)/lib/python3.12/site-packages/_rocm_sdk_devel
ERGO_ROCM10_CORE ?= $(ERGO_ROCM10_VENV)/lib/python3.12/site-packages/_rocm_sdk_core
ERGO_ROCM10_ENV = HIP_PATH=$(ERGO_ROCM10_DEVEL) ROCM_PATH=$(ERGO_ROCM10_DEVEL) CPATH=$(ERGO_ROCM10_CORE)/include:$(ERGO_ROCM10_CORE)/hsa/include CPLUS_INCLUDE_PATH=$(ERGO_ROCM10_CORE)/include:$(ERGO_ROCM10_CORE)/hsa/include

ERGO_ROCM10_LINEAR_BUILD_DIR ?= $(ERGO_ROCM10_BUILD_DIR)/linear
ERGO_ROCM10_LINEAR_FORMAT_OBJS = $(ERGO_ROCM10_LINEAR_BUILD_DIR)/ejwf_mxfp4_v1.o $(ERGO_ROCM10_LINEAR_BUILD_DIR)/ejwf_v1.o
.PHONY: ergo-rocm10-linear-test
ergo-rocm10-linear-test: tests/test_ergo_rocm_linear.hip ergo/rocm_linear.hip ergo/rocm_linear.h ergo/compute_backend.h ergo/formats/ejwf_mxfp4_v1.c ergo/formats/ejwf_mxfp4_v1.h ergo/formats/ejwf_v1.c ergo/formats/ejwf_v1.h
	@test -x "$(ERGO_ROCM10_HIPCC)" || { echo "ROCm 10.2 hipcc not found: set ERGO_ROCM10_VENV or ERGO_ROCM10_HIPCC" >&2; exit 2; }
	@mkdir -p "$(ERGO_ROCM10_LINEAR_BUILD_DIR)"
	$(CC) $(CFLAGS) -fPIC -I. -Iergo/formats -c ergo/formats/ejwf_mxfp4_v1.c -o "$(ERGO_ROCM10_LINEAR_BUILD_DIR)/ejwf_mxfp4_v1.o"
	$(CC) $(CFLAGS) -fPIC -I. -Iergo/formats -c ergo/formats/ejwf_v1.c -o "$(ERGO_ROCM10_LINEAR_BUILD_DIR)/ejwf_v1.o"
	$(ERGO_ROCM10_ENV) "$(ERGO_ROCM10_HIPCC)" --offload-arch=gfx1151 -O2 -ffp-contract=off -std=c++17 -DERGO_ROCM_TEST_HOOKS -I. -x hip tests/test_ergo_rocm_linear.hip ergo/rocm_linear.hip -x none $(ERGO_ROCM10_LINEAR_FORMAT_OBJS) -lm -o tests/test_ergo_rocm_linear$(EXE)
	./tests/test_ergo_rocm_linear$(EXE)

ERGO_ROCM10_BUILD_DIR ?= $(CURDIR)/build/ergo-rocm10
ERGO_ROCM10_OPS_SRCS = ergo/dense_cpu.c ergo/moe_cpu.c ergo/formats/ejwf_factor_cpu.c ergo/formats/ejwf_v1.c ergo/formats/ejwf_mxfp4_v1.c ergo/attention_cpu.c ergo/layer_cpu.c ergo/kv_cache.c ergo_math.c
ERGO_ROCM10_FIXTURES = tests/test_ergo_attention.c tests/test_ergo_moe.c tests/test_ergo_dense.c
.PHONY: ergo-rocm10-integration-test
ergo-rocm10-integration-test: $(ERGO_ROCM10_OPS_SRCS) $(ERGO_ROCM10_FIXTURES) tests/ergo_moe_resident_mxfp4_fixture.h ergo/rocm_linear.hip ergo/rocm_linear.h ergo/compute_backend.h
	@test -x "$(ERGO_ROCM10_HIPCC)" || { echo "ROCm 10.2 hipcc not found: set ERGO_ROCM10_VENV or ERGO_ROCM10_HIPCC" >&2; exit 2; }
	@set -e; d="$(ERGO_ROCM10_BUILD_DIR)"; mkdir -p "$$d"; \
	for src in $(ERGO_ROCM10_OPS_SRCS); do obj=$$(basename "$$src" .c); \
	  $(CC) $(CFLAGS) -fPIC -DERGO_USE_ROCM -I. -Iergo -Iergo/formats -c "$$src" -o "$$d/$$obj.o"; \
	done
	$(ERGO_ROCM10_ENV) "$(ERGO_ROCM10_HIPCC)" --offload-arch=gfx1151 -O2 -ffp-contract=off -std=c++17 -DERGO_ROCM_TEST_HOOKS -I. -c ergo/rocm_linear.hip -o "$(ERGO_ROCM10_BUILD_DIR)/rocm_linear.o"
	@set -e; d="$(ERGO_ROCM10_BUILD_DIR)"; \
	for test_src in $(ERGO_ROCM10_FIXTURES); do test=$$(basename "$$test_src" .c); \
	  test_flags=; if [ "$$test" = test_ergo_moe ]; then test_flags='-DERGO_TEST_ROCM -DERGO_ROCM_TEST_HOOKS'; fi; \
	  $(CC) $(CFLAGS) -fPIC $$test_flags -I. -Iergo -Iergo/formats -c "$$test_src" -o "$$d/$$test.o"; \
	  $(ERGO_ROCM10_ENV) "$(ERGO_ROCM10_HIPCC)" --offload-arch=gfx1151 -O2 -ffp-contract=off -std=c++17 \
	    "$$d/$$test.o" "$$d/dense_cpu.o" "$$d/moe_cpu.o" "$$d/ejwf_factor_cpu.o" "$$d/ejwf_v1.o" "$$d/ejwf_mxfp4_v1.o" \
	    "$$d/attention_cpu.o" "$$d/layer_cpu.o" "$$d/kv_cache.o" "$$d/ergo_math.o" \
	    "$$d/rocm_linear.o" -o "$$d/$$test" $(LDFLAGS); \
	  "$$d/$$test"; \
	done

ERGO_ROCM10_DECODE_BUILD_DIR ?= $(ERGO_ROCM10_BUILD_DIR)/decode
ERGO_ROCM10_DECODE_SRCS = ergo/model_cpu.c ergo/layer_cpu.c ergo/dense_cpu.c ergo/moe_cpu.c ergo/formats/ejwf_factor_cpu.c ergo/formats/ejwf_v1.c ergo/formats/ejwf_mxfp4_v1.c ergo/attention_cpu.c ergo/kv_cache.c ergo_math.c
.PHONY: ergo-rocm10-decode-test
ergo-rocm10-decode-test: tests/test_ergo_prefill_decode.c $(ERGO_ROCM10_DECODE_SRCS) ergo/rocm_linear.hip ergo/rocm_linear.h ergo/compute_backend.h tests/ergo_token_fixture.h
	@test -x "$(ERGO_ROCM10_HIPCC)" || { echo "ROCm 10.2 hipcc not found: set ERGO_ROCM10_VENV or ERGO_ROCM10_HIPCC" >&2; exit 2; }
	@set -e; d="$(ERGO_ROCM10_DECODE_BUILD_DIR)"; mkdir -p "$$d"; \
	for src in $(ERGO_ROCM10_DECODE_SRCS); do obj=$$(basename "$$src" .c); \
	  $(CC) $(CFLAGS) -fPIC -I. -Iergo -Iergo/formats -Itests -c "$$src" -o "$$d/$$obj.o"; \
	done
	$(CC) $(CFLAGS) -fPIC -DERGO_TEST_ROCM -I. -Iergo -Iergo/formats -Itests -c tests/test_ergo_prefill_decode.c -o "$(ERGO_ROCM10_DECODE_BUILD_DIR)/test_ergo_prefill_decode.o"
	$(ERGO_ROCM10_ENV) "$(ERGO_ROCM10_HIPCC)" --offload-arch=gfx1151 -O2 -ffp-contract=off -std=c++17 -I. -c ergo/rocm_linear.hip -o "$(ERGO_ROCM10_DECODE_BUILD_DIR)/rocm_linear.o"
	$(ERGO_ROCM10_ENV) "$(ERGO_ROCM10_HIPCC)" --offload-arch=gfx1151 -O2 -ffp-contract=off -std=c++17 \
	  "$(ERGO_ROCM10_DECODE_BUILD_DIR)/test_ergo_prefill_decode.o" \
	  "$(ERGO_ROCM10_DECODE_BUILD_DIR)/model_cpu.o" "$(ERGO_ROCM10_DECODE_BUILD_DIR)/layer_cpu.o" \
	  "$(ERGO_ROCM10_DECODE_BUILD_DIR)/dense_cpu.o" "$(ERGO_ROCM10_DECODE_BUILD_DIR)/moe_cpu.o" \
	  "$(ERGO_ROCM10_DECODE_BUILD_DIR)/ejwf_factor_cpu.o" "$(ERGO_ROCM10_DECODE_BUILD_DIR)/ejwf_v1.o" \
	  "$(ERGO_ROCM10_DECODE_BUILD_DIR)/ejwf_mxfp4_v1.o" "$(ERGO_ROCM10_DECODE_BUILD_DIR)/attention_cpu.o" \
	  "$(ERGO_ROCM10_DECODE_BUILD_DIR)/kv_cache.o" "$(ERGO_ROCM10_DECODE_BUILD_DIR)/ergo_math.o" \
	  "$(ERGO_ROCM10_DECODE_BUILD_DIR)/rocm_linear.o" -o "$(ERGO_ROCM10_DECODE_BUILD_DIR)/test_ergo_rocm_decode" $(LDFLAGS)
	HIP_VISIBLE_DEVICES=0 "$(ERGO_ROCM10_DECODE_BUILD_DIR)/test_ergo_rocm_decode"

ERGO_ROCM10_COMPARE_SRCS = tools/ergo_candidate_compare_probe.c tools/ergo_progress_status.c ergo/checkpoint_model.c ergo/model_cpu.c ergo_catalog.c ergo/weight_provider.c ergo/formats/ejwf_v1.c ergo/formats/ejwf_mxfp4_v1.c ergo/formats/ejwf_mxfp4_package.c ergo/formats/ejwf_factor_cpu.c ergo/layer_cpu.c ergo/dense_cpu.c ergo/moe_cpu.c ergo/attention_cpu.c ergo/kv_cache.c ergo_math.c
ERGO_ROCM10_COMPARE_BIN = $(ERGO_ROCM10_BUILD_DIR)/ergo_candidate_compare_probe_rocm10_hybrid
ERGO_ROCM10_MXFP4_SRCS = $(filter-out tools/ergo_candidate_compare_probe.c,$(ERGO_ROCM10_COMPARE_SRCS)) tools/ergo_ejwf_mxfp4_hello_world.c
ERGO_ROCM10_MXFP4_BIN = $(ERGO_ROCM10_BUILD_DIR)/ergo_ejwf_mxfp4_hello_world_rocm10
.PHONY: ergo-rocm10-build-compare ergo-rocm10-run-compare ergo-rocm10-build-mxfp4 ergo-rocm10-run-mxfp4
ergo-rocm10-build-compare: $(ERGO_ROCM10_COMPARE_SRCS) tools/ergo_progress_status.h ergo/checkpoint_model.h ergo/model_cpu.h ergo/rocm_linear.hip ergo/rocm_linear.h ergo/compute_backend.h tests/ergo_token_fixture.h
	@test -x "$(ERGO_ROCM10_HIPCC)" || { echo "ROCm 10.2 hipcc not found: set ERGO_ROCM10_VENV or ERGO_ROCM10_HIPCC" >&2; exit 2; }
	@set -e; d="$(ERGO_ROCM10_BUILD_DIR)"; mkdir -p "$$d"; \
	for src in $(ERGO_ROCM10_COMPARE_SRCS); do obj=$$(basename "$$src" .c); \
	  $(CC) $(CFLAGS) -fPIC -DERGO_USE_ROCM -DPREFIX_LAYERS=64 -I. -Iergo -Iergo/formats -Itests -c "$$src" -o "$$d/$$obj.o"; \
	done
	$(ERGO_ROCM10_ENV) "$(ERGO_ROCM10_HIPCC)" --offload-arch=gfx1151 -O2 -ffp-contract=off -std=c++17 -I. -c ergo/rocm_linear.hip -o "$(ERGO_ROCM10_BUILD_DIR)/rocm_linear.o"
	$(ERGO_ROCM10_ENV) "$(ERGO_ROCM10_HIPCC)" --offload-arch=gfx1151 -O2 -ffp-contract=off -std=c++17 \
	  "$(ERGO_ROCM10_BUILD_DIR)/ergo_candidate_compare_probe.o" \
	  "$(ERGO_ROCM10_BUILD_DIR)/ergo_progress_status.o" \
	  "$(ERGO_ROCM10_BUILD_DIR)/checkpoint_model.o" "$(ERGO_ROCM10_BUILD_DIR)/model_cpu.o" \
	  "$(ERGO_ROCM10_BUILD_DIR)/ergo_catalog.o" "$(ERGO_ROCM10_BUILD_DIR)/weight_provider.o" \
	  "$(ERGO_ROCM10_BUILD_DIR)/ejwf_v1.o" "$(ERGO_ROCM10_BUILD_DIR)/ejwf_mxfp4_v1.o" \
	  "$(ERGO_ROCM10_BUILD_DIR)/ejwf_mxfp4_package.o" "$(ERGO_ROCM10_BUILD_DIR)/ejwf_factor_cpu.o" \
	  "$(ERGO_ROCM10_BUILD_DIR)/layer_cpu.o" "$(ERGO_ROCM10_BUILD_DIR)/dense_cpu.o" \
	  "$(ERGO_ROCM10_BUILD_DIR)/moe_cpu.o" "$(ERGO_ROCM10_BUILD_DIR)/attention_cpu.o" \
	  "$(ERGO_ROCM10_BUILD_DIR)/kv_cache.o" "$(ERGO_ROCM10_BUILD_DIR)/ergo_math.o" \
	  "$(ERGO_ROCM10_BUILD_DIR)/rocm_linear.o" -o "$(ERGO_ROCM10_COMPARE_BIN)" $(LDFLAGS)

ERGO_VERBOSE_PROGRESS ?= 1
ERGO_ROCM10_OMP_THREADS ?= 16
ERGO_ROCM10_PREFILL_CHUNK_ROWS ?= 52
ergo-rocm10-run-compare: ergo-rocm10-build-compare
	@test -n "$(MODEL_DIR)" -a -n "$(OVERLAY_DIR)" -a -n "$(REPORT_PATH)" || { echo "set MODEL_DIR, OVERLAY_DIR and REPORT_PATH" >&2; exit 2; }
	$(ERGO_ROCM10_ENV) ERGO_VERBOSE_PROGRESS=$(ERGO_VERBOSE_PROGRESS) HIP_VISIBLE_DEVICES=0 "$(ERGO_ROCM10_COMPARE_BIN)" "$(MODEL_DIR)" "$(OVERLAY_DIR)" "$(REPORT_PATH)"

ergo-rocm10-build-mxfp4: $(ERGO_ROCM10_MXFP4_SRCS) tools/ergo_progress_status.h ergo/checkpoint_model.h ergo/model_cpu.h ergo/rocm_linear.hip ergo/rocm_linear.h ergo/compute_backend.h tests/ergo_token_fixture.h
	@test -x "$(ERGO_ROCM10_HIPCC)" || { echo "ROCm 10.2 hipcc not found: set ERGO_ROCM10_VENV or ERGO_ROCM10_HIPCC" >&2; exit 2; }
	@set -e; d="$(ERGO_ROCM10_BUILD_DIR)"; mkdir -p "$$d"; \
	for src in $(ERGO_ROCM10_MXFP4_SRCS); do obj=$$(basename "$$src" .c); \
	  $(CC) $(CFLAGS) -fPIC -DERGO_USE_ROCM -DERGO_PREFILL_CHUNK_ROWS=$(ERGO_ROCM10_PREFILL_CHUNK_ROWS) -DPREFIX_LAYERS=64 -I. -Iergo -Iergo/formats -Itests -c "$$src" -o "$$d/$$obj.o"; \
	done
	$(ERGO_ROCM10_ENV) "$(ERGO_ROCM10_HIPCC)" --offload-arch=gfx1151 -O2 -ffp-contract=off -std=c++17 -I. -c ergo/rocm_linear.hip -o "$(ERGO_ROCM10_BUILD_DIR)/rocm_linear.o"
	$(ERGO_ROCM10_ENV) "$(ERGO_ROCM10_HIPCC)" --offload-arch=gfx1151 -O2 -ffp-contract=off -std=c++17 \
	  "$(ERGO_ROCM10_BUILD_DIR)/ergo_ejwf_mxfp4_hello_world.o" \
	  "$(ERGO_ROCM10_BUILD_DIR)/ergo_progress_status.o" \
	  "$(ERGO_ROCM10_BUILD_DIR)/checkpoint_model.o" "$(ERGO_ROCM10_BUILD_DIR)/model_cpu.o" \
	  "$(ERGO_ROCM10_BUILD_DIR)/ergo_catalog.o" "$(ERGO_ROCM10_BUILD_DIR)/weight_provider.o" \
	  "$(ERGO_ROCM10_BUILD_DIR)/ejwf_v1.o" "$(ERGO_ROCM10_BUILD_DIR)/ejwf_mxfp4_v1.o" \
	  "$(ERGO_ROCM10_BUILD_DIR)/ejwf_mxfp4_package.o" "$(ERGO_ROCM10_BUILD_DIR)/ejwf_factor_cpu.o" \
	  "$(ERGO_ROCM10_BUILD_DIR)/layer_cpu.o" "$(ERGO_ROCM10_BUILD_DIR)/dense_cpu.o" \
	  "$(ERGO_ROCM10_BUILD_DIR)/moe_cpu.o" "$(ERGO_ROCM10_BUILD_DIR)/attention_cpu.o" \
	  "$(ERGO_ROCM10_BUILD_DIR)/kv_cache.o" "$(ERGO_ROCM10_BUILD_DIR)/ergo_math.o" \
	  "$(ERGO_ROCM10_BUILD_DIR)/rocm_linear.o" -o "$(ERGO_ROCM10_MXFP4_BIN)" $(LDFLAGS)

ergo-rocm10-run-mxfp4: ergo-rocm10-build-mxfp4
	@test -n "$(PACKAGE_DIR)" -a -n "$(REPORT_PATH)" || { echo "set PACKAGE_DIR and REPORT_PATH" >&2; exit 2; }
	$(ERGO_ROCM10_ENV) OMP_NUM_THREADS=$(ERGO_ROCM10_OMP_THREADS) ERGO_VERBOSE_PROGRESS=$(ERGO_VERBOSE_PROGRESS) HIP_VISIBLE_DEVICES=0 "$(ERGO_ROCM10_MXFP4_BIN)" "$(PACKAGE_DIR)" "$(REPORT_PATH)"

ERGO_ROCM10_SERVER_SRCS = $(filter-out tools/ergo_candidate_compare_probe.c tools/ergo_progress_status.c,$(ERGO_ROCM10_COMPARE_SRCS)) tools/ergo_ejwf_mxfp4_server.c
ERGO_ROCM10_SERVER_BIN = $(ERGO_ROCM10_BUILD_DIR)/ergo_ejwf_mxfp4_server_rocm10
.PHONY: ergo-rocm10-build-server
ergo-rocm10-build-server: $(ERGO_ROCM10_SERVER_SRCS) ergo/checkpoint_model.h ergo/model_cpu.h ergo/sha256.h ergo/rocm_linear.hip ergo/rocm_linear.h ergo/compute_backend.h
	@test -x "$(ERGO_ROCM10_HIPCC)" || { echo "ROCm 10.2 hipcc not found: set ERGO_ROCM10_VENV or ERGO_ROCM10_HIPCC" >&2; exit 2; }
	@set -e; d="$(ERGO_ROCM10_BUILD_DIR)"; mkdir -p "$$d"; \
	for src in $(ERGO_ROCM10_SERVER_SRCS); do obj=$$(basename "$$src" .c); \
	  $(CC) $(CFLAGS) -fPIC -DERGO_USE_ROCM -DERGO_PREFILL_CHUNK_ROWS=$(ERGO_ROCM10_PREFILL_CHUNK_ROWS) -DPREFIX_LAYERS=64 -I. -Iergo -Iergo/formats -Itests -c "$$src" -o "$$d/$$obj.o"; \
	done
	$(ERGO_ROCM10_ENV) "$(ERGO_ROCM10_HIPCC)" --offload-arch=gfx1151 -O2 -ffp-contract=off -std=c++17 -I. -c ergo/rocm_linear.hip -o "$(ERGO_ROCM10_BUILD_DIR)/rocm_linear.o"
	$(ERGO_ROCM10_ENV) "$(ERGO_ROCM10_HIPCC)" --offload-arch=gfx1151 -O2 -ffp-contract=off -std=c++17 \
	  "$(ERGO_ROCM10_BUILD_DIR)/ergo_ejwf_mxfp4_server.o" \
	  "$(ERGO_ROCM10_BUILD_DIR)/checkpoint_model.o" "$(ERGO_ROCM10_BUILD_DIR)/model_cpu.o" \
	  "$(ERGO_ROCM10_BUILD_DIR)/ergo_catalog.o" "$(ERGO_ROCM10_BUILD_DIR)/weight_provider.o" \
	  "$(ERGO_ROCM10_BUILD_DIR)/ejwf_v1.o" "$(ERGO_ROCM10_BUILD_DIR)/ejwf_mxfp4_v1.o" \
	  "$(ERGO_ROCM10_BUILD_DIR)/ejwf_mxfp4_package.o" "$(ERGO_ROCM10_BUILD_DIR)/ejwf_factor_cpu.o" \
	  "$(ERGO_ROCM10_BUILD_DIR)/layer_cpu.o" "$(ERGO_ROCM10_BUILD_DIR)/dense_cpu.o" \
	  "$(ERGO_ROCM10_BUILD_DIR)/moe_cpu.o" "$(ERGO_ROCM10_BUILD_DIR)/attention_cpu.o" \
	  "$(ERGO_ROCM10_BUILD_DIR)/kv_cache.o" "$(ERGO_ROCM10_BUILD_DIR)/ergo_math.o" \
	  "$(ERGO_ROCM10_BUILD_DIR)/rocm_linear.o" -o "$(ERGO_ROCM10_SERVER_BIN)" $(LDFLAGS)

# The logit probe is memory-bounded independently of the serving prefill size.
ERGO_ROCM10_PROBE_PREFILL_CHUNK_ROWS ?= 2
ERGO_ROCM10_LOGIT_PROBE_SRCS = $(filter-out tools/ergo_candidate_compare_probe.c tools/ergo_progress_status.c,$(ERGO_ROCM10_COMPARE_SRCS)) tools/ergo_greedy_logits_probe.c
ERGO_ROCM10_LOGIT_PROBE_BIN = $(ERGO_ROCM10_BUILD_DIR)/ergo_greedy_logits_probe_rocm10
.PHONY: ergo-rocm10-build-logit-probe
ergo-rocm10-build-logit-probe: $(ERGO_ROCM10_LOGIT_PROBE_SRCS) ergo/checkpoint_model.h ergo/model_cpu.h ergo/sha256.h ergo/rocm_linear.hip ergo/rocm_linear.h ergo/compute_backend.h
	@test -x "$(ERGO_ROCM10_HIPCC)" || { echo "ROCm 10.2 hipcc not found: set ERGO_ROCM10_VENV or ERGO_ROCM10_HIPCC" >&2; exit 2; }
	@set -e; d="$(ERGO_ROCM10_BUILD_DIR)"; mkdir -p "$$d"; \
	for src in $(ERGO_ROCM10_LOGIT_PROBE_SRCS); do obj=$$(basename "$$src" .c); \
	  $(CC) $(CFLAGS) -fPIC -DERGO_USE_ROCM -DPREFIX_LAYERS=64 -DERGO_PREFILL_CHUNK_ROWS=$(ERGO_ROCM10_PROBE_PREFILL_CHUNK_ROWS) -DERGO_PROBE_PREFILL_CHUNK_ROWS=$(ERGO_ROCM10_PROBE_PREFILL_CHUNK_ROWS) -I. -Iergo -Iergo/formats -Itests -c "$$src" -o "$$d/$$obj.o"; \
	done
	$(ERGO_ROCM10_ENV) "$(ERGO_ROCM10_HIPCC)" --offload-arch=gfx1151 -O2 -ffp-contract=off -std=c++17 -I. -c ergo/rocm_linear.hip -o "$(ERGO_ROCM10_BUILD_DIR)/rocm_linear.o"
	$(ERGO_ROCM10_ENV) "$(ERGO_ROCM10_HIPCC)" --offload-arch=gfx1151 -O2 -ffp-contract=off -std=c++17 \
	  "$(ERGO_ROCM10_BUILD_DIR)/ergo_greedy_logits_probe.o" \
	  "$(ERGO_ROCM10_BUILD_DIR)/checkpoint_model.o" "$(ERGO_ROCM10_BUILD_DIR)/model_cpu.o" \
	  "$(ERGO_ROCM10_BUILD_DIR)/ergo_catalog.o" "$(ERGO_ROCM10_BUILD_DIR)/weight_provider.o" \
	  "$(ERGO_ROCM10_BUILD_DIR)/ejwf_v1.o" "$(ERGO_ROCM10_BUILD_DIR)/ejwf_mxfp4_v1.o" \
	  "$(ERGO_ROCM10_BUILD_DIR)/ejwf_mxfp4_package.o" "$(ERGO_ROCM10_BUILD_DIR)/ejwf_factor_cpu.o" \
	  "$(ERGO_ROCM10_BUILD_DIR)/layer_cpu.o" "$(ERGO_ROCM10_BUILD_DIR)/dense_cpu.o" \
	  "$(ERGO_ROCM10_BUILD_DIR)/moe_cpu.o" "$(ERGO_ROCM10_BUILD_DIR)/attention_cpu.o" \
	  "$(ERGO_ROCM10_BUILD_DIR)/kv_cache.o" "$(ERGO_ROCM10_BUILD_DIR)/ergo_math.o" \
	  "$(ERGO_ROCM10_BUILD_DIR)/rocm_linear.o" -o "$(ERGO_ROCM10_LOGIT_PROBE_BIN)" $(LDFLAGS)

backend_runtime.o: backend_runtime.c backend_runtime.h parallelism.h
	$(CC) $(CFLAGS) $(NPU_BACKEND_CFLAGS) $(ROCM_BACKEND_CFLAGS) $(VULKAN_BACKEND_CFLAGS) -c backend_runtime.c -o $@

backend_npu.o: backend_npu.c backend_npu.h
	$(CC) $(CFLAGS) $(NPU_BACKEND_CFLAGS) -c backend_npu.c -o $@

npu-test: backend_npu.c backend_npu.h tests/test_backend_npu.c
	$(CC) $(CFLAGS) backend_npu.c tests/test_backend_npu.c -o backend_npu_test$(EXE) $(LDFLAGS)
	./backend_npu_test$(EXE)

backend_vulkan.o: backend_vulkan.c backend_vulkan.h
	$(CC) $(CFLAGS) $(VULKAN_BACKEND_CFLAGS) -c backend_vulkan.c -o $@

vulkan-test: backend_vulkan.c backend_vulkan.h tests/test_backend_vulkan.c
	$(CC) $(CFLAGS) backend_vulkan.c tests/test_backend_vulkan.c -o backend_vulkan_test$(EXE) $(LDFLAGS)
	./backend_vulkan_test$(EXE)

olmoe$(EXE): olmoe.c st.h json.h compat.h
	$(CC) $(CFLAGS) olmoe.c -o olmoe$(EXE) $(LDFLAGS)

# binario portabile da distribuire su altre macchine x86-64
portable:
	$(MAKE) glm$(EXE) ARCH=x86-64-v3

iobench$(EXE): iobench.c compat.h
	$(CC) $(CFLAGS) iobench.c -o $@ $(LDFLAGS)

tests/test_json$(EXE): tests/test_json.c json.h
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

tests/test_st$(EXE): tests/test_st.c st.h json.h compat.h
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

tests/test_ergo_stream$(EXE): tests/test_ergo_stream.c ergo_stream.h st.h json.h compat.h
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

tests/test_ergo_littlebit$(EXE): tests/test_ergo_littlebit.c ergo_littlebit.h
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

tests/test_ergo_littlebit_file$(EXE): tests/test_ergo_littlebit_file.c ergo_littlebit_file.h ergo_littlebit.h
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

tests/test_tier$(EXE): tests/test_tier.c tier.h
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

tests/test_grammar$(EXE): tests/test_grammar.c grammar.h
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

tests/test_backend_npu$(EXE): tests/test_backend_npu.c backend_npu.o tests/backend_native_plugin.so
	$(CC) $(CFLAGS) -DCOLI_ENABLE_NPU $< $(NPU_BACKEND_TEST_OBJ) -o $@ $(LDFLAGS)

tests/test_backend_vulkan$(EXE): tests/test_backend_vulkan.c tests/backend_vulkan_native_plugin.so
	$(CC) $(CFLAGS) -DCOLI_ENABLE_VULKAN -DCOLI_CUDA -DCOLI_VULKAN $< backend_vulkan.c -o $@ $(LDFLAGS)

tests/test_backend_runtime$(EXE): tests/test_backend_runtime.c backend_runtime.o
	$(CC) $(CFLAGS) $< backend_runtime.o $(NPU_BACKEND_RUNTIME_TEST_OBJ) $(VULKAN_BACKEND_RUNTIME_TEST_OBJ) -o $@ $(LDFLAGS)

# Multi-lane parallel scheduler test: always builds the runtime + NPU shim with
# -DCOLI_ENABLE_NPU so two lanes (cpu + npu) exercise the parallel/role paths,
# regardless of the top-level NPU= setting. Dedicated objects keep the default
# build objects untouched.
tests/backend_runtime_npu.o: backend_runtime.c backend_runtime.h parallelism.h
	$(CC) $(CFLAGS) -DCOLI_ENABLE_NPU -c backend_runtime.c -o $@

tests/test_backend_parallel$(EXE): tests/test_backend_parallel.c tests/backend_runtime_npu.o backend_npu.o
	$(CC) $(CFLAGS) -DCOLI_ENABLE_NPU $< tests/backend_runtime_npu.o backend_npu.o -o $@ $(LDFLAGS)

tests/backend_native_plugin.so: tests/backend_native_plugin.c
	$(CC) -shared -fPIC -O3 -Wall -Wextra -o $@ $<

tests/backend_vulkan_native_plugin.so: tests/backend_vulkan_native_plugin.c
	$(CC) -shared -fPIC -O3 -Wall -Wextra -o $@ $< -lvulkan

tests/test_qwen35_moe$(EXE): tests/test_qwen35_moe.c qwen35_moe$(EXE)
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

test-c: qwen35_moe$(EXE) $(TEST_BINS)
	@for test in $(TEST_BINS); do \
		echo "==> $$test"; \
		./$$test; \
		status=$$?; \
		if [ "$$status" -eq 77 ]; then \
			echo "skipped (exit 77)"; \
		elif [ "$$status" -ne 0 ]; then \
			exit 1; \
		fi; \
	done

test-python:
	$(PYTHON) -m unittest discover -s tests -p 'test_*.py'

# EJWF runtime's isolated unit fixtures are safe without model weights.
tests/test_ergo_cache$(EXE): tests/test_ergo_cache.c ergo/cache.c ergo/cache.h ergo/weight_provider.h
	$(CC) $(CFLAGS) -I. -Iergo $< ergo/cache.c -o $@ $(LDFLAGS)

tests/test_ergo_ejwf$(EXE): tests/test_ergo_ejwf.c ergo/formats/ejwf_v1.c ergo/formats/ejwf_v1.h
	$(CC) $(CFLAGS) -Iergo/formats tests/test_ergo_ejwf.c ergo/formats/ejwf_v1.c -o $@ $(LDFLAGS)

tests/test_ergo_ejwf_factor$(EXE): tests/test_ergo_ejwf_factor.c ergo/formats/ejwf_factor_cpu.c ergo/formats/ejwf_factor_cpu.h ergo/formats/ejwf_v1.h ergo_math.c ergo_math.h
	$(CC) $(CFLAGS) -I. -Iergo/formats tests/test_ergo_ejwf_factor.c ergo/formats/ejwf_factor_cpu.c ergo_math.c -o $@ $(LDFLAGS)

tests/test_ergo_ejwf_mxfp4$(EXE): tests/test_ergo_ejwf_mxfp4.c ergo/formats/ejwf_mxfp4_v1.c ergo/formats/ejwf_mxfp4_v1.h ergo/formats/ejwf_v1.c ergo/formats/ejwf_v1.h st.h
	$(CC) $(CFLAGS) -I. -Iergo/formats tests/test_ergo_ejwf_mxfp4.c ergo/formats/ejwf_mxfp4_v1.c ergo/formats/ejwf_v1.c -o $@ $(LDFLAGS)

tests/test_ergo_moe$(EXE): tests/test_ergo_moe.c tests/ergo_moe_resident_mxfp4_fixture.h ergo/moe_cpu.c ergo/moe_cpu.h ergo/compute_backend.h ergo/formats/ejwf_factor_cpu.c ergo/formats/ejwf_factor_cpu.h ergo/formats/ejwf_v1.c ergo/formats/ejwf_v1.h ergo/formats/ejwf_mxfp4_v1.c ergo/formats/ejwf_mxfp4_v1.h ergo/dense_cpu.c ergo/dense_cpu.h ergo/attention_cpu.c ergo/attention_cpu.h ergo/layer_cpu.c ergo/layer_cpu.h ergo/kv_cache.c ergo/kv_cache.h ergo_math.c ergo_math.h
	$(CC) $(CFLAGS) -I. -Iergo -Iergo/formats tests/test_ergo_moe.c ergo/moe_cpu.c ergo/formats/ejwf_factor_cpu.c ergo/formats/ejwf_v1.c ergo/formats/ejwf_mxfp4_v1.c ergo/dense_cpu.c ergo/attention_cpu.c ergo/layer_cpu.c ergo/kv_cache.c ergo_math.c -o $@ $(LDFLAGS)

tests/test_ergo_kv_cache$(EXE): tests/test_ergo_kv_cache.c ergo/kv_cache.c ergo/kv_cache.h
	$(CC) $(CFLAGS) -I. -Iergo tests/test_ergo_kv_cache.c ergo/kv_cache.c -o $@ $(LDFLAGS)

tests/test_ergo_attention$(EXE): tests/test_ergo_attention.c ergo/attention_cpu.c ergo/attention_cpu.h ergo/kv_cache.c ergo/kv_cache.h ergo_math.c ergo_math.h
	$(CC) $(CFLAGS) -I. -Iergo tests/test_ergo_attention.c ergo/attention_cpu.c ergo/kv_cache.c ergo_math.c -o $@ $(LDFLAGS)

tests/test_ergo_dense$(EXE): tests/test_ergo_dense.c ergo/dense_cpu.c ergo/dense_cpu.h ergo/moe_cpu.c ergo/moe_cpu.h ergo/formats/ejwf_factor_cpu.c ergo/formats/ejwf_factor_cpu.h ergo/formats/ejwf_v1.c ergo/formats/ejwf_v1.h ergo/formats/ejwf_mxfp4_v1.c ergo/formats/ejwf_mxfp4_v1.h ergo/attention_cpu.c ergo/attention_cpu.h ergo/layer_cpu.c ergo/layer_cpu.h ergo/kv_cache.c ergo/kv_cache.h
	$(CC) $(CFLAGS) -I. -Iergo -Iergo/formats tests/test_ergo_dense.c ergo/dense_cpu.c ergo/moe_cpu.c ergo/formats/ejwf_factor_cpu.c ergo/formats/ejwf_v1.c ergo/formats/ejwf_mxfp4_v1.c ergo/attention_cpu.c ergo/layer_cpu.c ergo/kv_cache.c ergo_math.c -o $@ $(LDFLAGS)

tests/test_ergo_prefill_decode$(EXE): tests/test_ergo_prefill_decode.c tests/ergo_token_fixture.h ergo/model_cpu.c ergo/model_cpu.h ergo/layer_cpu.c ergo/layer_cpu.h ergo/dense_cpu.c ergo/dense_cpu.h ergo/moe_cpu.c ergo/moe_cpu.h ergo/formats/ejwf_factor_cpu.c ergo/formats/ejwf_factor_cpu.h ergo/formats/ejwf_v1.c ergo/formats/ejwf_v1.h ergo/formats/ejwf_mxfp4_v1.c ergo/formats/ejwf_mxfp4_v1.h ergo/attention_cpu.c ergo/attention_cpu.h ergo/kv_cache.c ergo/kv_cache.h ergo/sha256.h ergo_math.c ergo_math.h
	$(CC) $(CFLAGS) -I. -Iergo -Iergo/formats -Itests tests/test_ergo_prefill_decode.c ergo/model_cpu.c ergo/layer_cpu.c ergo/dense_cpu.c ergo/moe_cpu.c ergo/formats/ejwf_factor_cpu.c ergo/formats/ejwf_v1.c ergo/formats/ejwf_mxfp4_v1.c ergo/attention_cpu.c ergo/kv_cache.c ergo_math.c -o $@ $(LDFLAGS)

tools/ergo_checkpoint_layer_probe$(EXE): tools/ergo_checkpoint_layer_probe.c ergo_catalog.c ergo_catalog.h st.h json.h compat.h ergo/sha256.h ergo/attention_cpu.c ergo/attention_cpu.h ergo/dense_cpu.c ergo/dense_cpu.h ergo/moe_cpu.c ergo/moe_cpu.h ergo/formats/ejwf_factor_cpu.c ergo/formats/ejwf_factor_cpu.h ergo/formats/ejwf_v1.h ergo/layer_cpu.c ergo/layer_cpu.h ergo/kv_cache.c ergo/kv_cache.h
	$(CC) $(CFLAGS) -I. -Iergo -Iergo/formats tools/ergo_checkpoint_layer_probe.c ergo_catalog.c ergo/attention_cpu.c ergo/dense_cpu.c ergo/moe_cpu.c ergo/formats/ejwf_factor_cpu.c ergo/layer_cpu.c ergo/kv_cache.c ergo_math.c -o $@ $(LDFLAGS)

tools/ergo_prefill_decode_probe$(EXE): tools/ergo_prefill_decode_probe.c ergo/checkpoint_model.c ergo/checkpoint_model.h ergo/model_cpu.c ergo/model_cpu.h ergo_catalog.c ergo_catalog.h st.h json.h compat.h ergo/weight_provider.c ergo/weight_provider.h ergo/formats/ejwf_v1.c ergo/formats/ejwf_v1.h ergo/formats/ejwf_mxfp4_v1.c ergo/formats/ejwf_mxfp4_package.c ergo/formats/ejwf_mxfp4_v1.h ergo/formats/ejwf_factor_cpu.c ergo/formats/ejwf_factor_cpu.h ergo/layer_cpu.c ergo/layer_cpu.h ergo/dense_cpu.c ergo/dense_cpu.h ergo/moe_cpu.c ergo/moe_cpu.h ergo/attention_cpu.c ergo/attention_cpu.h ergo/kv_cache.c ergo/kv_cache.h ergo/sha256.h ergo_math.c ergo_math.h tests/ergo_token_fixture.h
	$(CC) $(CFLAGS) -I. -Iergo -Iergo/formats -Itests tools/ergo_prefill_decode_probe.c ergo/checkpoint_model.c ergo/model_cpu.c ergo_catalog.c ergo/weight_provider.c ergo/formats/ejwf_v1.c ergo/formats/ejwf_mxfp4_v1.c ergo/formats/ejwf_mxfp4_package.c ergo/formats/ejwf_factor_cpu.c ergo/layer_cpu.c ergo/dense_cpu.c ergo/moe_cpu.c ergo/attention_cpu.c ergo/kv_cache.c ergo_math.c -o $@ $(LDFLAGS)

ergo-real-prefill-decode-probe: tools/ergo_prefill_decode_probe$(EXE)
	@test -n "$(MODEL_DIR)" -a -n "$(REPORT_PATH)" || { echo "set MODEL_DIR and REPORT_PATH" >&2; exit 2; }
	./tools/ergo_prefill_decode_probe$(EXE) "$(MODEL_DIR)" "$(REPORT_PATH)"

tools/ergo_candidate_compare_probe$(EXE): tools/ergo_candidate_compare_probe.c tools/ergo_progress_status.c tools/ergo_progress_status.h ergo/checkpoint_model.c ergo/checkpoint_model.h ergo/model_cpu.c ergo/model_cpu.h ergo_catalog.c ergo_catalog.h st.h json.h compat.h ergo/weight_provider.c ergo/weight_provider.h ergo/formats/ejwf_v1.c ergo/formats/ejwf_v1.h ergo/formats/ejwf_mxfp4_v1.c ergo/formats/ejwf_mxfp4_package.c ergo/formats/ejwf_mxfp4_v1.h ergo/formats/ejwf_factor_cpu.c ergo/formats/ejwf_factor_cpu.h ergo/layer_cpu.c ergo/layer_cpu.h ergo/dense_cpu.c ergo/dense_cpu.h ergo/moe_cpu.c ergo/moe_cpu.h ergo/attention_cpu.c ergo/attention_cpu.h ergo/kv_cache.c ergo/kv_cache.h ergo/sha256.h ergo_math.c ergo_math.h tests/ergo_token_fixture.h
	$(CC) $(CFLAGS) -I. -Iergo -Iergo/formats -Itests tools/ergo_candidate_compare_probe.c tools/ergo_progress_status.c ergo/checkpoint_model.c ergo/model_cpu.c ergo_catalog.c ergo/weight_provider.c ergo/formats/ejwf_v1.c ergo/formats/ejwf_mxfp4_v1.c ergo/formats/ejwf_mxfp4_package.c ergo/formats/ejwf_factor_cpu.c ergo/layer_cpu.c ergo/dense_cpu.c ergo/moe_cpu.c ergo/attention_cpu.c ergo/kv_cache.c ergo_math.c -o $@ $(LDFLAGS)

tools/ergo_candidate_compare_probe_full$(EXE): tools/ergo_candidate_compare_probe.c tools/ergo_progress_status.c tools/ergo_progress_status.h ergo/checkpoint_model.c ergo/checkpoint_model.h ergo/model_cpu.c ergo/model_cpu.h ergo_catalog.c ergo_catalog.h st.h json.h compat.h ergo/weight_provider.c ergo/weight_provider.h ergo/formats/ejwf_v1.c ergo/formats/ejwf_v1.h ergo/formats/ejwf_mxfp4_v1.c ergo/formats/ejwf_mxfp4_package.c ergo/formats/ejwf_mxfp4_v1.h ergo/formats/ejwf_factor_cpu.c ergo/formats/ejwf_factor_cpu.h ergo/layer_cpu.c ergo/layer_cpu.h ergo/dense_cpu.c ergo/dense_cpu.h ergo/moe_cpu.c ergo/moe_cpu.h ergo/attention_cpu.c ergo/attention_cpu.h ergo/kv_cache.c ergo/kv_cache.h ergo/sha256.h ergo_math.c ergo_math.h tests/ergo_token_fixture.h
	$(CC) $(CFLAGS) -DPREFIX_LAYERS=64 -I. -Iergo -Iergo/formats -Itests tools/ergo_candidate_compare_probe.c tools/ergo_progress_status.c ergo/checkpoint_model.c ergo/model_cpu.c ergo_catalog.c ergo/weight_provider.c ergo/formats/ejwf_v1.c ergo/formats/ejwf_mxfp4_v1.c ergo/formats/ejwf_mxfp4_package.c ergo/formats/ejwf_factor_cpu.c ergo/layer_cpu.c ergo/dense_cpu.c ergo/moe_cpu.c ergo/attention_cpu.c ergo/kv_cache.c ergo_math.c -o $@ $(LDFLAGS)

ergo-real-candidate-compare: tools/ergo_candidate_compare_probe$(EXE)
	@test -n "$(MODEL_DIR)" -a -n "$(OVERLAY_DIR)" -a -n "$(REPORT_PATH)" || { echo "set MODEL_DIR, OVERLAY_DIR and REPORT_PATH" >&2; exit 2; }
	./tools/ergo_candidate_compare_probe$(EXE) "$(MODEL_DIR)" "$(OVERLAY_DIR)" "$(REPORT_PATH)"

ergo-real-candidate-compare-full: tools/ergo_candidate_compare_probe_full$(EXE)
	@test -n "$(MODEL_DIR)" -a -n "$(OVERLAY_DIR)" -a -n "$(REPORT_PATH)" || { echo "set MODEL_DIR, OVERLAY_DIR and REPORT_PATH" >&2; exit 2; }
	./tools/ergo_candidate_compare_probe_full$(EXE) "$(MODEL_DIR)" "$(OVERLAY_DIR)" "$(REPORT_PATH)"

tools/ergo_failure_attribution_probe$(EXE): tools/ergo_failure_attribution_probe.c ergo/checkpoint_model.c ergo/checkpoint_model.h ergo/model_cpu.c ergo/model_cpu.h ergo_catalog.c ergo_catalog.h st.h json.h compat.h ergo/weight_provider.c ergo/weight_provider.h ergo/formats/ejwf_v1.c ergo/formats/ejwf_v1.h ergo/formats/ejwf_mxfp4_v1.c ergo/formats/ejwf_mxfp4_package.c ergo/formats/ejwf_mxfp4_v1.h ergo/formats/ejwf_factor_cpu.c ergo/formats/ejwf_factor_cpu.h ergo/layer_cpu.c ergo/layer_cpu.h ergo/dense_cpu.c ergo/dense_cpu.h ergo/moe_cpu.c ergo/moe_cpu.h ergo/attention_cpu.c ergo/attention_cpu.h ergo/kv_cache.c ergo/kv_cache.h ergo/sha256.h ergo_math.c ergo_math.h tests/ergo_token_fixture.h
	$(CC) $(CFLAGS) -I. -Iergo -Iergo/formats -Itests tools/ergo_failure_attribution_probe.c ergo/checkpoint_model.c ergo/model_cpu.c ergo_catalog.c ergo/weight_provider.c ergo/formats/ejwf_v1.c ergo/formats/ejwf_mxfp4_v1.c ergo/formats/ejwf_mxfp4_package.c ergo/formats/ejwf_factor_cpu.c ergo/layer_cpu.c ergo/dense_cpu.c ergo/moe_cpu.c ergo/attention_cpu.c ergo/kv_cache.c ergo_math.c -o $@ $(LDFLAGS)

ergo-real-failure-attribution-probe: tools/ergo_failure_attribution_probe$(EXE)
	@test -n "$(MODEL_DIR)" -a -n "$(OVERLAY_DIR)" -a -n "$(REPORT_PATH)" || { echo "set MODEL_DIR, OVERLAY_DIR and REPORT_PATH" >&2; exit 2; }
	./tools/ergo_failure_attribution_probe$(EXE) "$(MODEL_DIR)" "$(OVERLAY_DIR)" "$(REPORT_PATH)"

tests/test_ergo_catalog$(EXE): tests/test_ergo_catalog.c ergo_catalog.c ergo_catalog.h st.h
	$(CC) $(CFLAGS) tests/test_ergo_catalog.c ergo_catalog.c -o $@ $(LDFLAGS)

tests/test_ergo_sha256$(EXE): tests/test_ergo_sha256.c ergo/sha256.h
	$(CC) $(CFLAGS) -Iergo $< -o $@ $(LDFLAGS)

tests/test_ergo_weight_provider$(EXE): tests/test_ergo_weight_provider.c ergo/weight_provider.c ergo/weight_provider.h ergo_catalog.c ergo/formats/ejwf_v1.c
	$(CC) $(CFLAGS) -I. -Iergo -Iergo/formats tests/test_ergo_weight_provider.c ergo/weight_provider.c ergo_catalog.c ergo/formats/ejwf_v1.c -o $@ $(LDFLAGS)

tests/test_ergo_checkpoint_provider$(EXE): tests/test_ergo_checkpoint_provider.c ergo/checkpoint_model.c ergo/checkpoint_model.h ergo_catalog.c ergo/weight_provider.c ergo/formats/ejwf_v1.c ergo/formats/ejwf_mxfp4_v1.c ergo/formats/ejwf_mxfp4_package.c
	$(CC) $(CFLAGS) -DERGO_CHECKPOINT_MODEL_TEST_HOOKS -I. -Iergo -Iergo/formats tests/test_ergo_checkpoint_provider.c ergo/checkpoint_model.c ergo_catalog.c ergo/weight_provider.c ergo/formats/ejwf_v1.c ergo/formats/ejwf_mxfp4_v1.c ergo/formats/ejwf_mxfp4_package.c -o $@ $(LDFLAGS)

tests/test_ergo_progress_status$(EXE): tests/test_ergo_progress_status.c tools/ergo_progress_status.c tools/ergo_progress_status.h
	$(CC) $(CFLAGS) tests/test_ergo_progress_status.c tools/ergo_progress_status.c -o $@ $(LDFLAGS)

test-ergo: tests/test_ergo_cache$(EXE) tests/test_ergo_ejwf$(EXE) tests/test_ergo_ejwf_factor$(EXE) tests/test_ergo_ejwf_mxfp4$(EXE) tests/test_ergo_moe$(EXE) tests/test_ergo_kv_cache$(EXE) tests/test_ergo_attention$(EXE) tests/test_ergo_dense$(EXE) tests/test_ergo_prefill_decode$(EXE) tests/test_ergo_catalog$(EXE) tests/test_ergo_sha256$(EXE) tests/test_ergo_weight_provider$(EXE) tests/test_ergo_checkpoint_provider$(EXE) tests/test_ergo_progress_status$(EXE) test_ergo_runtime$(EXE)
	./tests/test_ergo_cache$(EXE)
	./tests/test_ergo_ejwf$(EXE)
	./tests/test_ergo_ejwf_factor$(EXE)
	./tests/test_ergo_ejwf_mxfp4$(EXE)
	./tests/test_ergo_moe$(EXE)
	./tests/test_ergo_kv_cache$(EXE)
	./tests/test_ergo_attention$(EXE)
	./tests/test_ergo_dense$(EXE)
	./tests/test_ergo_prefill_decode$(EXE)
	./tests/test_ergo_catalog$(EXE)
	./tests/test_ergo_sha256$(EXE)
	./tests/test_ergo_weight_provider$(EXE)
	./tests/test_ergo_checkpoint_provider$(EXE)
	@set -e; status_path=tests/.ergo-progress-status-$$$$.json; \
	  ./tests/test_ergo_progress_status$(EXE) "$$status_path"; \
	  $(PYTHON) -c 'import json,sys; json.load(open(sys.argv[1], encoding="utf-8"))' "$$status_path"; \
	  rm -f "$$status_path"
	@set +e; ./test_ergo_runtime$(EXE) --model-dir unavailable --overlay-dir unavailable --config-sha256 0000000000000000000000000000000000000000000000000000000000000000 --index-sha256 0000000000000000000000000000000000000000000000000000000000000000 --manifest-sha256 0000000000000000000000000000000000000000000000000000000000000000 --artifact-sha256 0000000000000000000000000000000000000000000000000000000000000000 --layer 1 --expert 1 --cache-bytes ' -1' >/dev/null 2>&1; rc=$$?; test $$rc -eq 2 && echo "Ergo CLI rejects malformed cache capacity"

# The probe binary is built for argument validation; real-data execution is separate.
ergo_runtime_objects = ergo_runtime.c ergo_catalog.c ergo/weight_provider.c ergo/cache.c ergo/formats/ejwf_v1.c ergo/formats/ejwf_factor_cpu.c ergo_math.c

test_ergo_runtime$(EXE): tests/test_runtime_comparison.c $(ergo_runtime_objects) ergo_runtime.h ergo_catalog.h st.h json.h ergo_math.h ergo/weight_provider.h ergo/cache.h ergo/formats/ejwf_v1.h ergo/formats/ejwf_factor_cpu.h ergo/sha256.h
	$(CC) $(CFLAGS) -I. -Iergo -Iergo/formats tests/test_runtime_comparison.c $(ergo_runtime_objects) -o $@ $(LDFLAGS)

ergo-real-probe: test_ergo_runtime$(EXE)
	@test -n "$(MODEL_DIR)" -a -n "$(OVERLAY_DIR)" -a -n "$(CONFIG_SHA256)" -a -n "$(INDEX_SHA256)" -a -n "$(MANIFEST_SHA256)" -a -n "$(ARTIFACT_SHA256)" || { echo "set MODEL_DIR, OVERLAY_DIR, CONFIG_SHA256, INDEX_SHA256, MANIFEST_SHA256, ARTIFACT_SHA256" >&2; exit 2; }
	./test_ergo_runtime$(EXE) --model-dir "$(MODEL_DIR)" --overlay-dir "$(OVERLAY_DIR)" --config-sha256 "$(CONFIG_SHA256)" --index-sha256 "$(INDEX_SHA256)" --manifest-sha256 "$(MANIFEST_SHA256)" --artifact-sha256 "$(ARTIFACT_SHA256)" --layer "$(LAYER)" --expert "$(EXPERT)" --token-id "$(TOKEN_ID)" --cache-bytes "$(CACHE_BYTES)"

test: test-c test-python test-ergo

# Local validation: one portable CPU build and dependency-free tests.
check:
	$(MAKE) clean
	$(MAKE) portable
	$(MAKE) test

clean:
	rm -f olmoe$(EXE) glm$(EXE) qwen35_moe$(EXE) ergo_stream_probe$(EXE) iobench$(EXE) backend_runtime.o backend_cuda.o backend_cuda_test$(EXE) backend_rocm.o backend_rocm_test$(EXE) backend_npu.o backend_npu_test$(EXE) backend_vulkan.o backend_vulkan_test$(EXE) tests/backend_runtime_npu.o tests/backend_native_plugin.so tests/backend_vulkan_native_plugin.so $(TEST_BINS) tests/test_ergo_cache$(EXE) tests/test_ergo_ejwf$(EXE) tests/test_ergo_ejwf_factor$(EXE) tests/test_ergo_ejwf_mxfp4$(EXE) tests/test_ergo_moe$(EXE) tests/test_ergo_kv_cache$(EXE) tests/test_ergo_attention$(EXE) tests/test_ergo_dense$(EXE) tests/test_ergo_prefill_decode$(EXE) tests/test_ergo_catalog$(EXE) tests/test_ergo_sha256$(EXE) tests/test_ergo_weight_provider$(EXE) tests/test_ergo_checkpoint_provider$(EXE) test_ergo_runtime$(EXE) tools/ergo_checkpoint_layer_probe$(EXE) tools/ergo_prefill_decode_probe$(EXE) tools/ergo_candidate_compare_probe$(EXE) tools/ergo_candidate_compare_probe_full$(EXE) tools/ergo_failure_attribution_probe$(EXE) tests/test_ergo_rocm_linear$(EXE)
	rm -rf tests/__pycache__

.PHONY: all glm qwen35_moe_build cuda-test rocm-test npu-test vulkan-test portable test-c test-python test test-ergo ergo-real-probe ergo-real-prefill-decode-probe ergo-real-candidate-compare ergo-real-candidate-compare-full ergo-real-failure-attribution-probe ergo-rocm10-build-compare ergo-rocm10-run-compare ergo-rocm10-build-mxfp4 ergo-rocm10-run-mxfp4 ergo-rocm10-linear-test check clean
