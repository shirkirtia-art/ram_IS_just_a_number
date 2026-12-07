SRC_DIR ?= $(patsubst %/,%,$(dir $(abspath $(firstword $(MAKEFILE_LIST)))))
BIN_DIR ?= $(shell [ -w "$(SRC_DIR)" ] && echo "$(SRC_DIR)/build" || echo "/tmp/vramx")
CUDA_ARCH ?= sm_86

NVCC ?= $(shell command -v nvcc 2>/dev/null)
ifeq ($(strip $(NVCC)),)
  USE_NVRTC ?= 1
else
  USE_NVRTC ?= 0
endif

HEADERS := \
	$(SRC_DIR)/vramx_pte.cuh \
	$(SRC_DIR)/slab_alloc.cuh \
	$(SRC_DIR)/bdi_codec.cuh \
	$(SRC_DIR)/page_view.cuh \
	$(SRC_DIR)/shared_basis_1t.cuh \
	$(SRC_DIR)/runtime_kernels.cuh \
	$(SRC_DIR)/vramx_ckpt.hpp \
	$(SRC_DIR)/disk_pool.hpp \
	$(SRC_DIR)/vramx_c_api.h \
	$(SRC_DIR)/runtime.hpp

TARGETS := \
	$(BIN_DIR)/test_phase1 \
	$(BIN_DIR)/test_phase2 \
	$(BIN_DIR)/test_phase3 \
	$(BIN_DIR)/bench_suite \
	$(BIN_DIR)/pure_vram_1t_engine \
	$(BIN_DIR)/libvramx.so

ifeq ($(USE_NVRTC),1)
  CXX ?= g++
  CUDA_INC_DIR ?= $(patsubst %/nvrtc.h,%,$(firstword $(wildcard \
	/usr/local/cuda/include/nvrtc.h \
	/usr/local/cuda-*/include/nvrtc.h \
	/usr/local/lib/python*/dist-packages/nvidia/cu*/include/nvrtc.h \
	/usr/include/nvrtc.h)))
  CUDA_LIB_DIR ?= $(patsubst %/,%,$(dir $(firstword $(wildcard \
	$(patsubst %/include,%/lib64,$(CUDA_INC_DIR))/libnvrtc.so* \
	$(patsubst %/include,%/lib,$(CUDA_INC_DIR))/libnvrtc.so* \
	/usr/local/cuda/lib64/libnvrtc.so* \
	/usr/lib/x86_64-linux-gnu/libnvrtc.so*))))
  NVRTC_SO := $(notdir $(firstword $(wildcard $(CUDA_LIB_DIR)/libnvrtc.so $(CUDA_LIB_DIR)/libnvrtc.so.*)))
  NVRTC_FLAG := $(if $(filter libnvrtc.so,$(NVRTC_SO)),-lnvrtc,-l:$(NVRTC_SO))
  CUDA_STUB_DIR := $(firstword $(wildcard $(CUDA_LIB_DIR)/stubs /usr/local/cuda/lib64/stubs))
  CUDA_STUB_FLAG := $(if $(CUDA_STUB_DIR),-L$(CUDA_STUB_DIR),)

  CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra -DVRAMX_USE_NVRTC -DVRAMX_SRC_DIR=\"$(SRC_DIR)\" -I$(CUDA_INC_DIR) -I$(SRC_DIR)
  LDFLAGS ?= -L$(CUDA_LIB_DIR) $(CUDA_STUB_FLAG) -Wl,-rpath,$(CUDA_LIB_DIR) $(NVRTC_FLAG) -lcuda -ldl
  COMPILE_ONE = $(CXX) $(CXXFLAGS) -x c++ $(1) -x none $(LDFLAGS) -o $@
  COMPILE_TWO = $(CXX) $(CXXFLAGS) -x c++ $(1) -x c++ $(2) -x none $(LDFLAGS) -o $@
  COMPILE_SHARED = $(CXX) $(CXXFLAGS) -fPIC -shared -x c++ $(1) -x c++ $(2) -x none $(LDFLAGS) -o $@
else
  NVCCFLAGS ?= -O2 -std=c++17 -arch=$(CUDA_ARCH) -lineinfo -Xcompiler "-Wall -Wextra" -DVRAMX_SRC_DIR=\"$(SRC_DIR)\" -I$(SRC_DIR)
  COMPILE_ONE = $(NVCC) $(NVCCFLAGS) $(1) -o $@
  COMPILE_TWO = $(NVCC) $(NVCCFLAGS) $(1) $(2) -o $@
  COMPILE_SHARED = $(NVCC) $(NVCCFLAGS) -Xcompiler "-fPIC" -shared $(1) $(2) -o $@
endif

.PHONY: all clean shared test bench 1t-vram-bench test_phase1 test_phase2 test_phase3 bench_suite pure_vram_1t_engine info

all: $(TARGETS)

shared: $(BIN_DIR)/libvramx.so

test_phase1: $(BIN_DIR)/test_phase1
test_phase2: $(BIN_DIR)/test_phase2
test_phase3: $(BIN_DIR)/test_phase3
bench_suite: $(BIN_DIR)/bench_suite
pure_vram_1t_engine: $(BIN_DIR)/pure_vram_1t_engine

$(BIN_DIR)/test_phase1: $(SRC_DIR)/test_phase1.cu $(HEADERS)
	@mkdir -p $(BIN_DIR)
	$(call COMPILE_ONE,$(SRC_DIR)/test_phase1.cu)

$(BIN_DIR)/test_phase2: $(SRC_DIR)/test_phase2.cu $(HEADERS)
	@mkdir -p $(BIN_DIR)
	$(call COMPILE_ONE,$(SRC_DIR)/test_phase2.cu)

$(BIN_DIR)/test_phase3: $(SRC_DIR)/runtime.cu $(SRC_DIR)/test_phase3.cu $(HEADERS)
	@mkdir -p $(BIN_DIR)
	$(call COMPILE_TWO,$(SRC_DIR)/runtime.cu,$(SRC_DIR)/test_phase3.cu)

$(BIN_DIR)/bench_suite: $(SRC_DIR)/runtime.cu $(SRC_DIR)/bench_suite.cu $(HEADERS)
	@mkdir -p $(BIN_DIR)
	$(call COMPILE_TWO,$(SRC_DIR)/runtime.cu,$(SRC_DIR)/bench_suite.cu)

$(BIN_DIR)/pure_vram_1t_engine: $(SRC_DIR)/runtime.cu $(SRC_DIR)/pure_vram_1t_engine.cu $(HEADERS)
	@mkdir -p $(BIN_DIR)
	$(call COMPILE_TWO,$(SRC_DIR)/runtime.cu,$(SRC_DIR)/pure_vram_1t_engine.cu)

$(BIN_DIR)/libvramx.so: $(SRC_DIR)/runtime.cu $(SRC_DIR)/vramx_c_api.cpp $(HEADERS)
	@mkdir -p $(BIN_DIR)
	$(call COMPILE_SHARED,$(SRC_DIR)/runtime.cu,$(SRC_DIR)/vramx_c_api.cpp)

test: $(BIN_DIR)/test_phase1 $(BIN_DIR)/test_phase2 $(BIN_DIR)/test_phase3
	$(BIN_DIR)/test_phase1
	$(BIN_DIR)/test_phase2
	$(BIN_DIR)/test_phase3

bench: $(BIN_DIR)/bench_suite
	$(BIN_DIR)/bench_suite

1t-vram-bench: $(BIN_DIR)/pure_vram_1t_engine
	$(BIN_DIR)/pure_vram_1t_engine

info:
	@echo "SRC_DIR=$(SRC_DIR)"
	@echo "BIN_DIR=$(BIN_DIR)"
	@echo "USE_NVRTC=$(USE_NVRTC)"
	@echo "NVCC=$(NVCC)"
	@echo "CUDA_INC_DIR=$(CUDA_INC_DIR)"
	@echo "CUDA_LIB_DIR=$(CUDA_LIB_DIR)"
	@echo "NVRTC_FLAG=$(NVRTC_FLAG)"

clean:
	rm -f $(TARGETS)
