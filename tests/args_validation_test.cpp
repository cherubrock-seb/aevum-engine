// Host test: Args::parse rejects option values that would crash or misbehave later.
#include "Args.h"
#include "Proof.h"
#include "clwrap.h"
#include "gpuid.h"
#include <cstdarg>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

// Minimal host-only stubs needed by Args.cpp (see tests/forced_fft_worktodo_regression_test.py).
void log(const char*, ...) {}
const char *VERSION = "args-validation-test";
u32 ProofSet::bestPower(u64) { return 0; }
double ProofSet::diskUsageGB(u64, u32) { return 0.0; }
std::vector<cl_device_id> getAllDeviceIDs() { return {}; }
std::string getBdfFromDevice(cl_device_id) { return {}; }
std::string getBoardName(cl_device_id) { return {}; }
std::string getDeviceName(cl_device_id) { return {}; }
std::string getDriverVersion(cl_device_id) { return {}; }
std::string getDriverVersionByPos(int) { return {}; }
std::string getUidFromBdf(const std::string&) { return {}; }
std::string getUidFromPos(int) { return {}; }
int getPosFromBdf(const std::string&) { return -1; }
int getPosFromUid(const std::string&) { return -1; }
int getPosFromPlatformDevice(int, int) { return -1; }
std::vector<std::string> split(const std::string& text, char delimiter) {
  std::vector<std::string> result;
  std::stringstream stream(text);
  std::string part;
  while (std::getline(stream, part, delimiter)) result.push_back(part);
  return result;
}

static int failures = 0;

static bool parses(const std::string& line) {
  Args args(true);
  try {
    args.parse(line);
    return true;
  } catch (...) {
    return false;
  }
}

static void expect(bool ok, const std::string& line, bool wantOk) {
  if (ok != wantOk) {
    std::cerr << "FAIL: \"" << line << "\" should be " << (wantOk ? "accepted" : "rejected") << "\n";
    ++failures;
  }
}

static void accepts(const std::string& line) { expect(parses(line), line, true); }
static void rejects(const std::string& line) { expect(parses(line), line, false); }

int main() {
  // -log 0 would divide by zero in the PRP loop; -save 0 makes Saver::trimFiles index v[-1];
  // -maxAlloc without a value did s.back() on an empty string.
  rejects("-log 0");
  rejects("-log 1500");
  accepts("-log 1000");
  accepts("-log 20000");
  rejects("-save 0");
  rejects("-save -1");
  accepts("-save 1");
  accepts("-save 5");
  rejects("-maxAlloc");
  accepts("-maxAlloc 4G");
  accepts("-maxAlloc 512");

  // -tune options: Tune::tune() ignores anything it does not recognise, so typos must be caught here.
  accepts("-tune");
  accepts("-tune noconfig,inplace,fp64,ntt,nofp32");
  accepts("-tune quick=1,minexp=3000000,maxexp=5000000000");
  accepts("-tune quick=10");
  rejects("-tune fp46");
  rejects("-tune minexponent=3000000");
  rejects("-tune maxexp=5e9");
  rejects("-tune minexp=");
  rejects("-tune quick=abc");
  rejects("-tune quick=0");
  rejects("-tune quick=11");

  // A negative number is the value of the preceding option, so -od can lower the FFT capacity.
  {
    Args args(true);
    bool ok = true;
    try { args.parse("-od -800"); } catch (...) { ok = false; }
    expect(ok && args.fftOverdrive > 0.19 && args.fftOverdrive < 0.21, "-od -800", true);
    ok = true;
    try { args.parse("-od -.5 -smallest"); } catch (...) { ok = false; }
    expect(ok && args.smallest && args.fftOverdrive < 1, "-od -.5 -smallest", true);
  }
  accepts("-od 5");
  rejects("-od -5 -bogus");
  rejects("-5");
  rejects("-od");

  if (failures) { std::cerr << failures << " args validation test(s) failed\n"; return 1; }
  std::cout << "args validation: OK\n";
  return 0;
}
