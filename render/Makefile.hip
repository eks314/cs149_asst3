# Build the renderer for AMD GPUs with ROCm/HIP. The CUDA sources are not modified:
# hip_compat/ provides cuda.h, cuda_runtime.h and driver_functions.h that map the CUDA API to HIP,
# and Thrust comes from rocThrust.
#
#   make -f Makefile.hip              optimized build for this machine's GPU (Radeon 780M, gfx1103)
#   make -f Makefile.hip DEBUG=1      -O0 -g build, like the original Makefile's flags
#   make -f Makefile.hip GPU_ARCH=gfx1100   build for another AMD GPU
#
# The original Makefile (nvcc) is untouched, so the same sources still build on NVIDIA.

EXECUTABLE := render

CU_FILES   := cudaRenderer.cu benchmark.cu
CC_FILES   := main.cpp display.cpp refRenderer.cpp \
              noise.cpp ppm.cpp sceneLoader.cpp

LOGS       := logs
OBJDIR     := objs_hip

GPU_ARCH   ?= gfx1103
HIPCC      ?= hipcc
CXX        := g++ -m64

ifeq ($(DEBUG),1)
    OPT := -O0 -g
else
    OPT := -O3
endif

CXXFLAGS   := $(OPT) -Wall -std=c++20
HIPFLAGS   := $(OPT) -std=c++20 -x hip --offload-arch=$(GPU_ARCH) -Ihip_compat \
              -Wno-unused-result -Wno-unused-value -Wno-deprecated-declarations
LDLIBS     := -lGL -lGLU -lglut

OBJS := $(addprefix $(OBJDIR)/, $(CC_FILES:.cpp=.o) $(CU_FILES:.cu=.o))

.PHONY: default clean check check-all

default: $(EXECUTABLE)

$(OBJDIR):
	mkdir -p $(OBJDIR)

# Link with hipcc so the HIP runtime library is pulled in.
$(EXECUTABLE): $(OBJS)
	$(HIPCC) $(OPT) -o $@ $(OBJS) $(LDLIBS)

$(OBJDIR)/%.o: %.cpp | $(OBJDIR)
	$(CXX) $< $(CXXFLAGS) -c -o $@

$(OBJDIR)/%.o: %.cu $(wildcard *.cu_inl) $(wildcard *.h) $(wildcard hip_compat/*.h) | $(OBJDIR)
	$(HIPCC) $(HIPFLAGS) $< -c -o $@

clean:
	rm -rf $(OBJDIR) *~ $(EXECUTABLE) $(LOGS)

check: default
	./checker.py

check-all: default
	echo "rgb rgby rand10k rand100k rand1M biglittle littlebig pattern micro2M bouncingballs fireworks hypnosis snow snowsingle" | tr " " "\n" | xargs -I {} bash -c "./render -c {} 2>&1 | tee check/{}.out"
