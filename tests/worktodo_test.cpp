// Host test for the standalone worktodo.txt handling (Worktodo.cpp).
#include "Task.h"
#include "Worktodo.h"
#include "Args.h"
#include "CycleFile.h"
#include "Proof.h"
#include "clwrap.h"
#include "gpuid.h"

#include <cstdarg>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

// Minimal host-only stubs (see tests/forced_fft_worktodo_regression_test.py).
void log(const char*, ...) {}
const char *VERSION = "worktodo-test";
CycleFile::CycleFile(const fs::path& path) : name(path), f{} {}
CycleFile::~CycleFile() = default;
File* CycleFile::operator->() { return nullptr; }
File& CycleFile::operator*() { throw std::runtime_error("unused CycleFile stub"); }
void CycleFile::reset() { f.reset(); }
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
static void require(bool ok, const char* what) {
  if (!ok) { std::cerr << "FAIL: " << what << "\n"; ++failures; }
}

static const fs::path root = fs::temp_directory_path() / "aevum-worktodo-test";

// Write `lines` as worktodo-0.txt in a fresh directory and ask Worktodo for a task.
static std::optional<Task> taskFrom(const std::string& name, const std::string& lines) {
  fs::path dir = root / name;
  fs::remove_all(dir);
  fs::create_directories(dir);
  const fs::path saved = fs::current_path();
  fs::current_path(dir);
  { std::ofstream(dir / "worktodo-0.txt", std::ios::binary) << lines; }
  Args args(true);
  std::optional<Task> task;
  try {
    task = Worktodo::getTask(args, 0);
  } catch (...) {
    fs::current_path(saved);
    throw;
  }
  fs::current_path(saved);
  return task;
}

int main() {
  // An exponent of 2^32 or more must not be truncated to 32 bits.
  {
    auto t = taskFrom("u64-prp", "PRP=N/A,1,2,4300000013,-1,77,0\n");
    require(t && t->kind == Task::PRP && t->exponent == 4300000013ull, "PRP exponent >= 2^32 is kept whole");
    t = taskFrom("u64-cert", "Cert=B2EE67DC0A514753E488794C9DD6F6BD,1,2,4300000013,-1,162105\n");
    require(t && t->kind == Task::CERT && t->exponent == 4300000013ull, "Cert exponent >= 2^32 is kept whole");
  }

  fs::remove_all(root);
  if (failures) { std::cerr << failures << " worktodo test(s) failed\n"; return 1; }
  std::cout << "worktodo: OK\n";
  return 0;
}
