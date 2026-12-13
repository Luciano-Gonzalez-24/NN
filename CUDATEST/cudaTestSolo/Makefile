NVCC = nvcc
TARGET = red_cuadratica
SRC = main.cu

# Flags de compilación
NVCC_FLAGS = -O3 -std=c++14
OMP_FLAGS = -Xcompiler -fopenmp
LDFLAGS = -lcublas -lcudnn

all: $(TARGET)

$(TARGET): $(SRC)
	$(NVCC) $(NVCC_FLAGS) $(OMP_FLAGS) $(SRC) -o $(TARGET) $(LDFLAGS)

run: $(TARGET)
	./$(TARGET)

clean:
	rm -f $(TARGET)

.PHONY: all run clean