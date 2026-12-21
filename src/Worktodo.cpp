// Copyright (C) Mihai Preda.

#include "Worktodo.h"

#include "Task.h"
#include "File.h"
#include "common.h"
#include "Args.h"
#include "FFTConfig.h"
#include "fs.h"
#include "Primes.h"

#include <cassert>
#include <string>
#include <optional>
#include <charconv>
#include <cinttypes>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <mutex>

namespace {

bool isHex(const string& s) {
  u32 dummy{};
  const char *end = s.c_str() + s.size();
  auto[ptr, ec] = std::from_chars(s.c_str(), end, dummy, 16);
  return (ptr == end);
}

// Examples:
// PRP=FEEE9DCD59A0855711265C1165C4C693,1,2,124647911,-1,77,0
// DoubleCheck=E0F583710728343C61643028FBDBA0FB,70198703,75,1
// Cert=B2EE67DC0A514753E488794C9DD6F6BD,1,2,82997591,-1,162105
std::optional<Task> parse(const std::string& line) {
  if (line.empty() || line[0] == '#') { return {}; }

  // The line keeps its "\n" (or "\r\n"); strip it so that a last field such as the exponent parses.
  vector<string> topParts = split(rstripNewline(line), '=');

  bool isPRP = false;
  bool isLL = false;
  bool isCERT = false;

  if (topParts.size() == 2) {
    string kind = topParts.front();
    if (kind == "PRP" || kind == "PRPDC") {
      isPRP = true;
    } else if (kind == "Test" || kind == "DoubleCheck") {
      isLL = true;
    } else if (kind == "Cert") {
      isCERT = true;
    }
  }

  if (isPRP || isLL) {
    vector<string> parts = split(topParts.back(), ',');
    if (!parts.empty() && (parts.front() == "N/A" || parts.front().empty())) {
      parts.erase(parts.begin()); // skip empty AID
    }

    string AID;
    if (!parts.empty() && parts.front().size() == 32 && isHex(parts.front())) {
      AID = parts.front();
      parts.erase(parts.begin());
    }

    // PRP lines are "k,b,n,c,..." and only k=1, b=2, c=-1 is a Mersenne number; anything else (k*2^n-1, 2^n+1, base 3)
    // is not ours and must not be run as exponent k.  The bare "E,..." form is used by Test=/DoubleCheck= lines;
    // a PRP line may also give just the exponent ("PRP=118063003", the form the help documents).
    bool mersenne = parts.size() >= 4 && parts[0] == "1" && parts[1] == "2" && parts[3] == "-1";
    bool bare = isLL ? !parts.empty() : parts.size() == 1;
    string s = mersenne ? parts[2] : (bare ? parts[0] : "");

    const char *end = s.c_str() + s.size();
    u64 exp{};
    auto [ptr, _] = from_chars(s.c_str(), end, exp, 10);
    if (ptr != end) { exp = 0; }
    // Task::execute silently retargets a composite exponent to the previous prime.  That is a convenience for
    // "-prp <random>" timing runs; an assignment line with a composite exponent is a mistake, and running a
    // different exponent under its AID would report the wrong result.  Ignore the line instead.
    if (exp > 1000 && !Primes{}.isPrime(exp)) {
      log("worktodo.txt line ignored, exponent %" PRIu64 " is not prime: \"%s\"\n", exp, rstripNewline(line).c_str());
      return {};
    }
    if (exp > 1000) { return {{isPRP ? Task::PRP : Task::LL, exp, AID, line, 0}}; }
  }
  if (isCERT) {
    vector<string> parts = split(topParts.back(), ',');
    if (!parts.empty() && parts.front().size() == 32 && isHex(parts.front())) {
      string AID;
      AID = parts.front();
      parts.erase(parts.begin());

      if (parts.size() == 5 && parts[0] == "1" && parts[1] == "2" && parts[3] == "-1") {
	string s = parts[2];
	const char *end = s.c_str() + s.size();
	u64 exp{0};
	from_chars(s.c_str(), end, exp, 10);
	s = parts[4];
	end = s.c_str() + s.size();
	u64 squarings{0};
	from_chars(s.c_str(), end, squarings, 10);
//printf ("Exec cert %d %d \n", (int) exp, (int) squarings);
	if (exp > 1000 && squarings > 100) { return {{Task::CERT, exp, AID, line, u32(squarings) }}; }
      }
    }
  }
  log("worktodo.txt line ignored: \"%s\"\n", rstripNewline(line).c_str());
  return {};
}

// Whether Task::execute can pick an FFT for the task.  An exponent that no FFT can run would throw in
// Task::execute and end the worker; the line is never deleted, so every restart would pick it and die again,
// and the work behind it would never run.  Return false only when the plan is known to be outside its valid
// exponent range: AUTO finds no admissible FFT3161 plan, or a normal explicit plan is too large or too small.
// Pseudo-selectors and unrelated configuration errors retain their existing execution-time behavior.
static bool fftCanRun(const Args& args, const Task& task) {
  if (args.fftSpec.empty()) {
    try {
      (void) FFTConfig::bestFit(args, task.exponent, args.fftSpec);
      return true;
    } catch (const char* mes) {
      if (strcmp(mes, "No admissible FFT3161 plan")) throw;
      log("No FFT can run exponent %" PRIu64 "; skipping worktodo line \"%s\"\n",
          task.exponent, rstripNewline(task.line).c_str());
      return false;
    }
  }

  try {
    // A normal explicit plan parses as an FFTConfig directly. Pseudo-selectors
    // such as throughput:auto do not and intentionally bypass this preflight.
    FFTConfig raw{args.fftSpec};
    (void) raw;
  } catch (...) {
    return true;
  }

  try {
    (void) FFTConfig::bestFit(args, task.exponent, args.fftSpec);
    return true;
  } catch (const std::runtime_error& e) {
    const string message = e.what();
    const bool capacity =
        message.find("too large for exponent") != string::npos ||
        message.find("too small for exponent") != string::npos;

    if (!capacity) throw;

    log("Forced FFT %s cannot run worktodo line \"%s\"; skipping it.\n",
        args.fftSpec.c_str(), rstripNewline(task.line).c_str());
    return false;
  }
}

// Among the valid tasks from fileName, return the "best" which means the smallest CERT, or otherwise the exponent PRP/LL
static std::optional<Task> bestTask(const Args& args, const fs::path& fileName, bool smallest) {
  optional<Task> best;
  File fi = File::openRead(fileName);
  // A missing file means no work; any other failure to open it (permissions, I/O error) must not look like an empty
  // queue, which ends the run with exit code 0 as if all the work were done.
  if (!fi && errno != ENOENT) {
    log("Can't read '%s': %s\n", fileName.string().c_str(), strerror(errno));
    throw "worktodo file unreadable";
  }
  for (const string& line : fi) {
    optional<Task> task = parse(line);
    // A Cert line whose start-value file is not here cannot run: isCERT would throw and end the worker, and since
    // Cert lines take priority over PRP/LL the worker would be wedged for good.  Skip the line until the file appears.
    if (task && task->kind == Task::CERT && !std::filesystem::exists("M" + to_string(task->exponent) + ".cert")) {
      log("Cert start file M%" PRIu64 ".cert not found; skipping that worktodo line for now\n", task->exponent);
      continue;
    }
    if (task && (!best
                 || (best->kind != Task::CERT && task->kind == Task::CERT)
                 || ((best->kind != Task::CERT || task->kind == Task::CERT) && smallest && task->exponent < best->exponent))) {
      // Checked only for a line that would become the best task, so a long worktodo file does not call bestFit per line.
      if (!fftCanRun(args, *task)) continue;
      best = task;
    }
  }
  return best;
}

string workName(i32 instance) { return "worktodo-" + to_string(instance) + ".txt"; }

optional<Task> getWork(Args& args, i32 instance) {
  string filename = workName(instance);           // Used for printf statements.  Using fd::path is problematic because it 8-bit char in Linux and 16-bit char in Windows.
  fs::path localWork = filename;

  // Try to get a task from the local worktodo-<N> file.
  if (optional<Task> task = bestTask(args, localWork, args.smallest)) { return task; }

  if (args.masterDir.empty()) { log("No work to do found.  Add work to %s.\n", filename.c_str()); return {}; }

  filename = "worktodo.txt";
  fs::path worktodo = args.masterDir / filename;

  /*
    We need to aquire a task from the global worktodo.txt, and "atomically"
    add the task to the local worktodo-N.txt and remove it from worktodo.txt

    Below we call the global worktodo.txt "global worktodo", and worktodo-N.txt "local worktodo".

    We want to avoid filesystem-based locking, so we approximate it this way:
    1. read the file-size of the global worktodo
    2. read one task from the global worktodo
    3. append the task to the local worktodo
    4. write the new content of the global worktodo without the task to a temporary file
    5. compare the size of the global worktodo with its initial size (as an heuristic to detect modifications to it)
    6a. if the size is not changed, rename the temporary file to global worktodo and done
    6b. if the size is changed (i.e. global worktodo was modified in the meantime):
       7. remove the task from the local worktodo (undo the local task add)
       8. start again (from step 1)
  */

  // The size heuristic below guards against other processes.  Within this process the workers start together and
  // would all read the same file and pick the same task, so serialize the claim itself.
  static std::mutex claimMutex;
  std::lock_guard<std::mutex> claimLock(claimMutex);

  for (int retry = 0; retry < 2; ++retry) {
    u64 initialSize = fileSize(worktodo);
    if (!initialSize) { return {}; }

    optional<Task> task = bestTask(args, worktodo, args.smallest);
    if (!task) { return {}; }

    string workLine = task->line;
    File::append(localWork, workLine);

    if (deleteLine(worktodo, workLine, initialSize)) {
      return task;
    }

    // Undo add to local worktodo. Attempt twice.
    bool found = deleteLine(localWork, workLine) || deleteLine(localWork, workLine);
    assert(found);
    if (!found) { return {}; }
  }

  log("Could not extract a task from '%s'\n", filename.c_str());
  // must be tough luck to be preempted twice while mutating the global worktodo
  assert(false);
  return {};
}

} // namespace

std::optional<Task> Worktodo::getTask(Args &args, i32 instance) {
  if (instance == 0) {
    if (args.prpExp) {
      u64 exp = args.prpExp;
      args.prpExp = 0;
      return Task{Task::PRP, exp};
    } else if (args.llExp) {
      u64 exp = args.llExp;
      args.llExp = 0;
      return Task{Task::LL, exp};
    } else if (!args.verifyPath.empty()) {
      auto path = args.verifyPath;
      args.verifyPath.clear();
      return Task{.kind=Task::VERIFY, .verifyPath=path};
    }
  }
  return getWork(args, instance);
}

bool Worktodo::deleteTask(const Task &task, i32 instance) {
  // Some tasks don't originate in worktodo.txt and thus don't need deleting.
  if (task.line.empty()) { return true; }
  return deleteLine(workName(instance), task.line);
}
