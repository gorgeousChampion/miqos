#include <iostream>
#include "hardware.hpp"

using namespace std;

int main() {
    cout << "miqos - Hardware Profiler\n\n";

    detect_hardware();

    return 0;
}