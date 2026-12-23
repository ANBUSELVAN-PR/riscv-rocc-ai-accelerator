# =============================================================================
# File        : sim/Makefile
# Project     : RISC-V RoCC AI Coprocessor with Scratchpad Data Reuse
# Track       : [SW] Partner B - Verilator Simulation & Verification
# Description : Automated Verilator build, cycle-accurate simulation, lint,
#               and GTKWave waveform viewer targets.
# =============================================================================

VERILATOR ?= verilator
GTKWAVE   ?= gtkwave

TOP_MODULE := rocc_ai_accel
RTL_DIR    := ../rtl
TB_DIR     := ../tb
BUILD_DIR  := build

RTL_FILES := \
	mac_pe.sv \
	mac_array_4x4.sv \
	scratchpad_mem.sv \
	post_process.sv \
	rocc_ai_accel.sv

RTL_SRCS := $(addprefix $(RTL_DIR)/,$(RTL_FILES))
TB_SRCS  := $(TB_DIR)/tb_rocc_ai_accel.cpp

VCD_FILE := $(BUILD_DIR)/wave.vcd

# Verilator's generated Makefile forbids spaces in $(CURDIR).
# If the workspace path contains spaces, stage clean symlinks under /tmp.
HAS_SPACE := $(word 2,$(CURDIR))

ifeq ($(HAS_SPACE),)
OBJ_DIR  := obj_dir
SIM_BIN  := $(OBJ_DIR)/V$(TOP_MODULE)
MODEL_HEADER_DIR := $(abspath ../sw/model/exports/mnist_int8)
else
STAGE_DIR := /tmp/rocc_verilator_$(USER)
OBJ_DIR   := $(STAGE_DIR)/sim/obj_dir
SIM_BIN   := obj_dir/V$(TOP_MODULE)
MODEL_HEADER_DIR := $(STAGE_DIR)/model
endif

VERILATOR_FLAGS := \
	--cc \
	--exe \
	--build \
	--trace \
	-Wall \
	-j 0 \
	--top-module $(TOP_MODULE) \
	-I$(RTL_DIR) \
	-I$(MODEL_HEADER_DIR) \
	--Mdir obj_dir

.PHONY: all sim wave lint clean help

all: sim

ifeq ($(HAS_SPACE),)
$(SIM_BIN): $(RTL_SRCS) $(TB_SRCS)
	$(VERILATOR) $(VERILATOR_FLAGS) $(RTL_SRCS) $(TB_SRCS)

sim: $(SIM_BIN)
	@mkdir -p $(BUILD_DIR)
	./$(SIM_BIN) $(VCD_FILE)
else
$(OBJ_DIR)/V$(TOP_MODULE): $(RTL_SRCS) $(TB_SRCS)
	@mkdir -p $(STAGE_DIR)/sim $(OBJ_DIR)
	@ln -sfn "$(STAGE_DIR)/model/mnist_model_data.h" "$(OBJ_DIR)/mnist_model_data.h"
	@ln -sfn "$(abspath $(TB_DIR)/mnist_four_inputs.h)" "$(OBJ_DIR)/mnist_four_inputs.h"
	@ln -sfn "$(abspath $(RTL_DIR))" $(STAGE_DIR)/rtl
	@ln -sfn "$(abspath $(TB_DIR))" $(STAGE_DIR)/tb
	@ln -sfn "$(abspath ../sw/model/exports/mnist_int8)" $(STAGE_DIR)/model
	@cd $(STAGE_DIR)/sim && $(VERILATOR) $(VERILATOR_FLAGS) $(RTL_SRCS) $(TB_SRCS)
	@mkdir -p obj_dir
	@cp -f $(OBJ_DIR)/V$(TOP_MODULE) obj_dir/V$(TOP_MODULE)

sim: $(OBJ_DIR)/V$(TOP_MODULE)
	@mkdir -p $(BUILD_DIR)
	./obj_dir/V$(TOP_MODULE) $(VCD_FILE)
endif

wave: sim
	$(GTKWAVE) $(VCD_FILE) &

lint:
	$(VERILATOR) --lint-only -Wall $(RTL_SRCS)

clean:
	rm -rf obj_dir $(BUILD_DIR)
ifneq ($(HAS_SPACE),)
	rm -rf $(STAGE_DIR)
endif

help:
	@echo "Available targets:"
	@echo "  make sim   - Compile with Verilator and run cycle-accurate testbench"
	@echo "  make wave  - Run simulation and open VCD waveform in GTKWave"
	@echo "  make lint  - Run Verilator strict (-Wall) lint check on rtl/*.sv"
	@echo "  make clean - Remove obj_dir/ and build/ artifacts"

# -------------------------------------------------------------------------
# Dataset-specific simulation targets (Fashion-MNIST, KMNIST)
# -------------------------------------------------------------------------
ifeq ($(HAS_SPACE),)
sim-fmnist:
	@mkdir -p $(BUILD_DIR)
	$(VERILATOR) $(VERILATOR_FLAGS) -DDATASET=1 -I"$(abspath ../sw/model/exports/fashion-mnist_int8)" $(RTL_SRCS) $(TB_SRCS)
	@mkdir -p $(BUILD_DIR)
	./obj_dir/Vrocc_ai_accel $(VCD_FILE)

sim-kmnist:
	@mkdir -p $(BUILD_DIR)
	$(VERILATOR) $(VERILATOR_FLAGS) -DDATASET=2 -I"$(abspath ../sw/model/exports/kmnist_int8)" $(RTL_SRCS) $(TB_SRCS)
	@mkdir -p $(BUILD_DIR)
	./obj_dir/Vrocc_ai_accel $(VCD_FILE)
else
sim-fmnist:
	@mkdir -p $(STAGE_DIR)/sim $(OBJ_DIR)
	@ln -sfn "$(abspath $(TB_DIR)/fashion_mnist_model_data.h)" "$(OBJ_DIR)/fashion_mnist_model_data.h"
	@ln -sfn "$(abspath $(TB_DIR)/fashion_mnist_four_inputs.h)" "$(OBJ_DIR)/fashion_mnist_four_inputs.h"
	@ln -sfn "$(abspath $(RTL_DIR))" $(STAGE_DIR)/rtl
	@ln -sfn "$(abspath $(TB_DIR))" $(STAGE_DIR)/tb
	@ln -sfn "$(abspath ../sw/model/exports/fashion-mnist_int8)" $(STAGE_DIR)/model
	@cd $(STAGE_DIR)/sim && $(VERILATOR) $(VERILATOR_FLAGS) -DDATASET=1 -I$(STAGE_DIR)/model $(RTL_SRCS) $(TB_SRCS)
	@mkdir -p obj_dir
	@cp -f $(OBJ_DIR)/Vrocc_ai_accel obj_dir/Vrocc_ai_accel
	@mkdir -p $(BUILD_DIR)
	./obj_dir/Vrocc_ai_accel $(VCD_FILE)

sim-kmnist:
	@mkdir -p $(STAGE_DIR)/sim $(OBJ_DIR)
	@ln -sfn "$(abspath $(TB_DIR)/kmnist_model_data.h)" "$(OBJ_DIR)/kmnist_model_data.h"
	@ln -sfn "$(abspath $(TB_DIR)/kmnist_four_inputs.h)" "$(OBJ_DIR)/kmnist_four_inputs.h"
	@ln -sfn "$(abspath $(RTL_DIR))" $(STAGE_DIR)/rtl
	@ln -sfn "$(abspath $(TB_DIR))" $(STAGE_DIR)/tb
	@ln -sfn "$(abspath ../sw/model/exports/kmnist_int8)" $(STAGE_DIR)/model
	@cd $(STAGE_DIR)/sim && $(VERILATOR) $(VERILATOR_FLAGS) -DDATASET=2 -I$(STAGE_DIR)/model $(RTL_SRCS) $(TB_SRCS)
	@mkdir -p obj_dir
	@cp -f $(OBJ_DIR)/Vrocc_ai_accel obj_dir/Vrocc_ai_accel
	@mkdir -p $(BUILD_DIR)
	./obj_dir/Vrocc_ai_accel $(VCD_FILE)
endif
