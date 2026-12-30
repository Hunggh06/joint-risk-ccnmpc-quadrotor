CC ?= gcc
CFLAGS ?= -O3 -Wall -Wextra -std=c99 -Iinclude
LDFLAGS ?= -lm

UNAME_S := $(shell uname -s 2>/dev/null || echo Linux)
ifeq ($(UNAME_S),Darwin)
    SHARED_EXT := dylib
    SHARED_FLAGS := -dynamiclib -fPIC
else
    SHARED_EXT := so
    SHARED_FLAGS := -shared -fPIC
endif

CORE_SRCS = src/quad_dynamics.c src/env_corridor.c src/voxel_ocbe.c \
            src/fov_depth_kf.c src/horizon_cov.c src/joint_nmpc.c \
            src/smc_tracker.c src/ccmpc_api.c

SHARED_LIB = build/libccmpc_controller.$(SHARED_EXT)

.PHONY: all clean

all: build/ccmpc_sim_optimized build/ccmpc_sim_uniform build/ccmpc_sim $(SHARED_LIB)

build:
	mkdir -p build

build/ccmpc_sim_optimized: src/main.c $(CORE_SRCS) | build
	$(CC) $(CFLAGS) -DCCMPC_DEFAULT_RISK_MODE=0 -o $@ src/main.c $(CORE_SRCS) $(LDFLAGS)

build/ccmpc_sim_uniform: src/main.c $(CORE_SRCS) | build
	$(CC) $(CFLAGS) -DCCMPC_DEFAULT_RISK_MODE=1 -o $@ src/main.c $(CORE_SRCS) $(LDFLAGS)

build/ccmpc_sim: src/main.c $(CORE_SRCS) | build
	$(CC) $(CFLAGS) -DCCMPC_DEFAULT_RISK_MODE=0 -o $@ src/main.c $(CORE_SRCS) $(LDFLAGS)

$(SHARED_LIB): $(CORE_SRCS) | build
	$(CC) $(CFLAGS) -DCCMPC_BUILD_DLL $(SHARED_FLAGS) -o $@ $(CORE_SRCS) $(LDFLAGS)

clean:
	rm -rf build
