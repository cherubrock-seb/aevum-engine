// Host-only test: a -tune timing that failed its check (Gpu::timePRP returns infinity) is never recorded in tune.txt.

#include "TuneEntry.h"

#include <cmath>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

// Minimal host-only stubs needed by FFTConfig.cpp (see type4_pfa9_plan_test.cpp).
void log(const char*, ...) {}
std::vector<std::string> split(const std::string& text, char delimiter) {
  std::vector<std::string> result;
  std::stringstream stream(text);
  std::string part;
  while (std::getline(stream, part, delimiter)) result.push_back(part);
  return result;
}

static int failures = 0;
static void require(bool ok, const std::string& what) {
  if (!ok) { std::cerr << "FAIL: " << what << "\n"; ++failures; }
}

int main() {
  FFTConfig small{"1:256:2:256"};
  FFTConfig large{"1:1K:8:256"};

  std::vector<TuneEntry> results;
  require(TuneEntry{500.0, small}.update(results), "a finite timing is recorded");
  require(results.size() == 1, "one entry after the first timing");

  double const inf = std::numeric_limits<double>::infinity();
  require(!TuneEntry{inf, large}.update(results), "an infinite (failed) timing is not recorded");
  require(!TuneEntry{std::nan(""), large}.update(results), "a NaN timing is not recorded");
  require(results.size() == 1 && results[0].cost == 500.0, "failed timings leave the results untouched");

  require(TuneEntry{900.0, large}.update(results), "a larger FFT with a finite timing is still recorded");
  require(results.size() == 2, "two entries after a valid larger FFT");

  if (failures) { std::cerr << failures << " failure(s)\n"; return 1; }
  std::cout << "tune_failed_timing_test: ok\n";
  return 0;
}
