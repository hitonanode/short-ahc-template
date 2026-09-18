a.out: main.cpp CMakeLists.txt
	cmake -S . -B build
	cmake --build build -j
	cp build/a.out a.out
