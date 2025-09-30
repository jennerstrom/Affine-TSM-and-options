# Compiler and flags
CXX := g++
CXXFLAGS := -Wall -Wextra -std=c++17

# Source and build directories
SRC_DIR := src
OBJ_DIR := build
BIN := app

# All .cpp files in src
SRCS := $(wildcard $(SRC_DIR)/*.cpp)
# Convert each .cpp into a .o inside build/
OBJS := $(SRCS:$(SRC_DIR)/%.cpp=$(OBJ_DIR)/%.o)

# Default target
all: $(BIN)

# Link objects into final binary
$(BIN): $(OBJS)
	$(CXX) $(CXXFLAGS) $^ -o $@

# Compile each .cpp into .o
$(OBJ_DIR)/%.o: $(SRC_DIR)/%.cpp
	@mkdir -p $(OBJ_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

# Clean build files
clean:
	rm -rf $(OBJ_DIR) $(BIN)

.PHONY: all clean