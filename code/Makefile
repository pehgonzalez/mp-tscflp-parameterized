# Builds the forest dynamic program with the flags of the runs reported in the paper.
CXX      ?= g++
CXXFLAGS ?= -O2 -std=c++20

build/mp_forest_dp: mp_forest_dp.cpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) -o $@ $<

clean:
	rm -rf build

.PHONY: clean
