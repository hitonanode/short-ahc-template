a.out: main.cpp CMakeLists.txt
	cmake -S . -B build -DCMAKE_CXX_COMPILER=g++-16
	cmake --build build -j
	cp build/a.out a.out
