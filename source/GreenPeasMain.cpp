/// Standard headers
#include <iostream>

auto gpMain(int argc, char **argv) -> int {
  (void)argc;
  (void)argv;
  std::cerr << "The artifact evaluation CLI requires a CUDA build. "
               "Use the Python API for CPU compilation with Stim.\n";
  return 1;
}
