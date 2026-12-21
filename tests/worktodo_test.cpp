// Host test for the standalone worktodo.txt handling (Worktodo.cpp).
#include "Task.h"
#include "Worktodo.h"
#include "fs.h"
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
#include <set>
#include <thread>
#include <vector>
#ifndef _WIN32
#include <unistd.h>
#endif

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
static std::optional<Task> taskFrom(const std::string& name, const std::string& lines,
                                    const std::vector<std::string>& extraFiles = {}) {
  fs::path dir = root / name;
  fs::remove_all(dir);
  fs::create_directories(dir);
  for (const auto& f : extraFiles) { std::ofstream(dir / f, std::ios::binary) << "x"; }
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
    t = taskFrom("u64-cert", "Cert=B2EE67DC0A514753E488794C9DD6F6BD,1,2,4300000013,-1,162105\n", {"M4300000013.cert"});
    require(t && t->kind == Task::CERT && t->exponent == 4300000013ull, "Cert exponent >= 2^32 is kept whole");
  }

  // Only Mersenne "1,2,E,-1" PRP lines, or a bare exponent, are ours; other k,b,n,c forms are ignored,
  // and every accepted form parses whatever the line ending.
  {
    const std::string aid = "FEEE9DCD59A0855711265C1165C4C693";
    for (const char* eol : {"\n", "\r\n"}) {
      std::string e = eol;
      auto t = taskFrom("prp-mersenne", "PRP=" + aid + ",1,2,124647911,-1,77,0" + e);
      require(t && t->kind == Task::PRP && t->exponent == 124647911u && t->AID == aid, "PRP=AID,1,2,E,-1,...");
      t = taskFrom("prp-short", "PRP=1,2,124647911,-1" + e);
      require(t && t->kind == Task::PRP && t->exponent == 124647911u, "PRP=1,2,E,-1");
      t = taskFrom("prp-bare", "PRP=118063003" + e);
      require(t && t->kind == Task::PRP && t->exponent == 118063003u && t->AID.empty(), "bare PRP=E");
      t = taskFrom("prp-bare-na", "PRP=N/A,118063003" + e);
      require(t && t->kind == Task::PRP && t->exponent == 118063003u, "PRP=N/A,E");
      t = taskFrom("prp-bare-aid", "PRP=" + aid + ",118063003" + e);
      require(t && t->kind == Task::PRP && t->exponent == 118063003u && t->AID == aid, "PRP=AID,E");
      t = taskFrom("ll-bare", "Test=70198703" + e);
      require(t && t->kind == Task::LL && t->exponent == 70198703u, "bare Test=E");
      t = taskFrom("dc", "DoubleCheck=" + aid + ",70198703,75,1" + e);
      require(t && t->kind == Task::LL && t->exponent == 70198703u && t->AID == aid, "DoubleCheck=AID,E,75,1");
      require(t && t->line == "DoubleCheck=" + aid + ",70198703,75,1" + e, "Task::line keeps the verbatim line");

      require(!taskFrom("prp-k", "PRP=" + aid + ",10223,2,31172165,-1,77,0" + e), "k*2^n-1 PRP line is not run as exponent k");
      require(!taskFrom("prp-plus", "PRP=" + aid + ",1,2,124647911,1,77,0" + e), "2^n+1 PRP line is ignored");
      require(!taskFrom("prp-base3", "PRP=" + aid + ",1,3,124647911,-1,77,0" + e), "base-3 PRP line is ignored");
      require(!taskFrom("prp-multi", "PRP=124647911,77" + e), "multi-field non-Mersenne PRP line is ignored");
      require(!taskFrom("prp-text", "PRP=abc" + e), "non-numeric PRP line is ignored");
    }
  }

  // A composite exponent in an assignment line is ignored, not run as the previous prime under its AID.
  {
    require(!taskFrom("composite-prp", "PRP=N/A,1,2,124647913,-1,77,0\n"), "composite PRP exponent is ignored");
    require(!taskFrom("composite-ll", "Test=70198705\n"), "composite LL exponent is ignored");
    auto t = taskFrom("composite-skip", "PRP=N/A,1,2,124647913,-1,77,0\nPRP=N/A,1,2,124647911,-1,77,0\n");
    require(t && t->exponent == 124647911u, "a composite line does not block the next line");
  }

  // Workers in one process that start together must not claim the same task from the shared worktodo.txt.
  {
    const int nWorkers = 8;
    for (int round = 0; round < 20; ++round) {
      fs::path dir = root / "claim";
      fs::remove_all(dir);
      fs::create_directories(dir / "master");
      const fs::path saved = fs::current_path();
      fs::current_path(dir);
      const u64 exps[] = {124647911, 118063003, 70198703, 100000007, 1000003, 2000003, 3000017, 4000037};
      {
        std::ofstream f(dir / "master" / "worktodo.txt", std::ios::binary);
        for (u64 e : exps) { f << "PRP=N/A,1,2," << e << ",-1,77,0\n"; }
      }
      Args args(true);
      args.masterDir = dir / "master";
      std::vector<std::optional<Task>> got(nWorkers);
      {
        std::vector<std::thread> threads;
        for (int i = 0; i < nWorkers; ++i) {
          threads.emplace_back([&, i] { got[i] = Worktodo::getTask(args, i + 1); });
        }
        for (auto& t : threads) { t.join(); }
      }
      fs::current_path(saved);
      std::set<u64> claimed;
      for (auto& t : got) { if (t) { claimed.insert(t->exponent); } }
      if (claimed.size() != size_t(nWorkers)) {
        require(false, "each concurrent worker claims a different task");
        break;
      }
    }
  }

  // A Cert line without its M<E>.cert start file is skipped, so it does not wedge the worker ahead of other work.
  {
    const std::string cert = "Cert=B2EE67DC0A514753E488794C9DD6F6BD,1,2,82997591,-1,162105\n";
    const std::string prp = "PRP=N/A,1,2,124647911,-1,77,0\n";
    auto t = taskFrom("cert-missing", cert + prp);
    require(t && t->kind == Task::PRP && t->exponent == 124647911u, "Cert line without its .cert file is skipped");
    t = taskFrom("cert-present", prp + cert, {"M82997591.cert"});
    require(t && t->kind == Task::CERT && t->exponent == 82997591u, "Cert line with its .cert file runs first");
  }

  // With AUTO FFT selection, an exponent no FFT can run is skipped instead of ending the worker.
  {
    const std::string next = "PRP=N/A,1,2,1257787,-1,77,0\n";
    auto t = taskFrom("auto-tiny", "PRP=N/A,1,2,1009,-1,77,0\n" + next);
    require(t && t->exponent == 1257787u, "AUTO: an exponent too small for every FFT is skipped");
    t = taskFrom("auto-huge", "PRP=N/A,1,2,9000000001,-1,77,0\n" + next);
    require(t && t->exponent == 1257787u, "AUTO: an exponent too large for every FFT is skipped");
    t = taskFrom("auto-ok", next);
    require(t && t->exponent == 1257787u, "AUTO: a runnable exponent is kept");
  }

  // A missing worktodo file is "no work"; one that exists but cannot be read is an error, not an empty queue.
  {
    fs::path dir = root / "missing";
    fs::remove_all(dir);
    fs::create_directories(dir);
    const fs::path saved = fs::current_path();
    fs::current_path(dir);
    Args args(true);
    bool missingIsNoWork = false;
    try { missingIsNoWork = !Worktodo::getTask(args, 0); } catch (...) {}
    fs::current_path(saved);
    require(missingIsNoWork, "a missing worktodo file is no work");
#ifndef _WIN32
    if (geteuid() != 0) {  // root can read a mode-000 file
      dir = root / "unreadable";
      fs::remove_all(dir);
      fs::create_directories(dir);
      { std::ofstream(dir / "worktodo-0.txt") << "PRP=N/A,1,2,124647911,-1,77,0\n"; }
      fs::permissions(dir / "worktodo-0.txt", fs::perms::none);
      fs::current_path(dir);
      bool threw = false;
      try { (void) Worktodo::getTask(args, 0); } catch (...) { threw = true; }
      fs::current_path(saved);
      fs::permissions(dir / "worktodo-0.txt", fs::perms::owner_all);
      require(threw, "an unreadable worktodo file is an error, not no work");
    }
#endif
  }

  // deleteLine leaves no "<path>-<threadid>" temp file behind when it fails.
  {
    fs::path dir = root / "deleteline";
    fs::remove_all(dir);
    fs::create_directories(dir);
    const fs::path file = dir / "worktodo.txt";
    { std::ofstream(file, std::ios::binary) << "PRP=N/A,1,2,124647911,-1,77,0\n"; }
    require(!deleteLine(file, "PRP=N/A,1,2,118063003,-1,77,0\n"), "deleteLine of an absent line fails");
    require(!deleteLine(file, "PRP=N/A,1,2,124647911,-1,77,0\n", 1), "deleteLine fails when the size changed");
    require(std::distance(fs::directory_iterator(dir), fs::directory_iterator()) == 1, "failed deleteLine leaves no temp file");
    require(deleteLine(file, "PRP=N/A,1,2,124647911,-1,77,0\n"), "deleteLine of a present line succeeds");
    require(fs::file_size(file) == 0 && std::distance(fs::directory_iterator(dir), fs::directory_iterator()) == 1,
            "deleteLine removes the line and leaves no temp file");
  }

  fs::remove_all(root);
  if (failures) { std::cerr << failures << " worktodo test(s) failed\n"; return 1; }
  std::cout << "worktodo: OK\n";
  return 0;
}
