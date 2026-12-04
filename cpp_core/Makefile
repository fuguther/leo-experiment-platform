# Native-only fallback when CMake or the Python build stack is unavailable.
CXX = clang++
MODE ?= release
BUILD ?= ../out/cpp20-make-$(MODE)
CPPFLAGS += -Iinclude
CXXFLAGS += -std=c++20 -Wall -Wextra -Wpedantic -MMD -MP
ifeq ($(MODE),sanitize)
CXXFLAGS += -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer
LDFLAGS += -fsanitize=address,undefined
else
CXXFLAGS += -O3 -march=native -DNDEBUG
endif
SOURCES := $(wildcard src/*.cpp)
OBJECTS := $(patsubst src/%.cpp,$(BUILD)/%.o,$(SOURCES))
TESTS := $(patsubst tests/%.cpp,$(BUILD)/%,$(wildcard tests/test_*.cpp))
PROBES :=
ifneq ($(and $(wildcard src/geometry.cpp),$(wildcard src/link_budget.cpp)),)
PROBES += $(BUILD)/geometry_probe
endif
ifneq ($(wildcard src/inference.cpp),)
PROBES += $(BUILD)/inference_probe
endif

.PHONY: all test
all: $(BUILD)/contract_smoke $(TESTS) $(PROBES)

test: all
	@set -e; for test in $(BUILD)/contract_smoke $(TESTS); do "$$test"; done

$(BUILD):
	mkdir -p $@

$(BUILD)/%.o: src/%.cpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(BUILD)/contract_smoke: tests/contract_smoke.cpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< $(LDFLAGS) -o $@

$(BUILD)/%: tests/%.cpp $(OBJECTS) | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< $(OBJECTS) $(LDFLAGS) -o $@

-include $(wildcard $(BUILD)/*.d)
