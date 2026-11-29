HIPCC ?= /opt/rocm/bin/hipcc
ARCH ?= gfx1151
HIPFLAGS := -O3 -std=c++17 --offload-arch=$(ARCH) -I/opt/rocm/include
CXXFLAGS := -O3 -std=c++17 -D__HIP_PLATFORM_AMD__ -I/opt/rocm/include
LDFLAGS := -L/opt/rocm/lib -lamdhip64 -lrocblas -Wl,-rpath,/opt/rocm/lib

all: verify_fixture kokoro_bench_hip kokoro_hip_cli

kokoro_kernels.o: kokoro_kernels.hip kokoro_kernels.h
	$(HIPCC) $(HIPFLAGS) -c kokoro_kernels.hip -o kokoro_kernels.o

kokoro_engine.o: kokoro_engine.cpp kokoro_engine.h kokoro_kernels.h khip_loader.h
	g++ $(CXXFLAGS) -c kokoro_engine.cpp -o kokoro_engine.o

verify_fixture.o: verify_fixture.cpp kokoro_engine.h khip_loader.h
	g++ $(CXXFLAGS) -c verify_fixture.cpp -o verify_fixture.o

kokoro_bench_hip.o: kokoro_bench_hip.cpp kokoro_engine.h
	g++ $(CXXFLAGS) -c kokoro_bench_hip.cpp -o kokoro_bench_hip.o

kokoro_hip_cli.o: kokoro_hip_cli.cpp kokoro_engine.h
	g++ $(CXXFLAGS) -c kokoro_hip_cli.cpp -o kokoro_hip_cli.o

verify_fixture: verify_fixture.o kokoro_engine.o kokoro_kernels.o
	$(HIPCC) --offload-arch=$(ARCH) verify_fixture.o kokoro_engine.o kokoro_kernels.o $(LDFLAGS) -o verify_fixture

kokoro_bench_hip: kokoro_bench_hip.o kokoro_engine.o kokoro_kernels.o
	$(HIPCC) --offload-arch=$(ARCH) kokoro_bench_hip.o kokoro_engine.o kokoro_kernels.o $(LDFLAGS) -o kokoro_bench_hip

kokoro_hip_cli: kokoro_hip_cli.o kokoro_engine.o kokoro_kernels.o
	$(HIPCC) --offload-arch=$(ARCH) kokoro_hip_cli.o kokoro_engine.o kokoro_kernels.o $(LDFLAGS) -o kokoro_hip_cli

clean:
	rm -f *.o verify_fixture kokoro_bench_hip kokoro_hip_cli
