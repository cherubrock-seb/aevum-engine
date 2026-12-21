// Host-only test: ProofSet::save() must read every proof point back, in release (-DNDEBUG) builds too, and throw when the
// point cannot be written.  The read-back used to be an assert(), so a write that failed after fwrite() returned (an
// error at flush time, e.g. ENOSPC) went unnoticed until the proof was built at the end of the test.
//
// Build this with -DNDEBUG: that is how the shipped binary is built, and how the old assert-only check vanished.

#include "Proof.h"
#include "File.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

namespace fs = std::filesystem;

static int failures = 0;

static void check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
  }
}

// True if ProofSet::save threw a WriteError.
static bool saveThrows(u64 E, u32 power, u64 k, const Words& words) {
  try {
    ProofSet::save(E, power, k, words);
  } catch (const WriteError&) {
    return true;
  } catch (...) {
    std::fprintf(stderr, "save threw something other than WriteError\n");
    return true;
  }
  return false;
}

int main() {
  char dirTemplate[] = "proof_save_readback_XXXXXX";
  if (!mkdtemp(dirTemplate)) { std::perror("mkdtemp"); return 2; }
  std::string dir = dirTemplate;
  if (chdir(dir.c_str())) { std::perror("chdir"); return 2; }

  const u64 E = 9689;
  const u32 power = 3;
  ProofSet ps{E, power};          // creates <E>/proof
  fs::path proofDir = fs::path(std::to_string(E)) / "proof";

  Words words = makeWords(E, 3);
  for (u32 i = 0; i < words.size(); ++i) { words[i] = 0x9e3779b9u * (i + 1); }
  words.back() &= (1u << (E % 32)) - 1;

  // A normal save succeeds and loads back equal.
  u64 k1 = ps.next(0);
  check(!saveThrows(E, power, k1, words), "a normal save threw");
  bool loaded = false;
  try { loaded = ProofSet::load(E, power, k1) == words; } catch (...) {}
  check(loaded, "a normal save does not load back equal");

  // The point file is /dev/full: fopen and fwrite succeed, the flush on close fails with ENOSPC.
  u64 k2 = ps.next(k1);
  if (fs::exists("/dev/full")) {
    fs::create_symlink("/dev/full", proofDir / std::to_string(k2));
    check(saveThrows(E, power, k2, words), "a save whose flush fails did not throw");
    fs::remove(proofDir / std::to_string(k2));
  }

  // The proof directory is read-only: the open fails (skipped when running as root, which ignores the mode).
  u64 k3 = ps.next(k2);
  if (geteuid() != 0) {
    chmod(proofDir.string().c_str(), 0555);
    check(saveThrows(E, power, k3, words), "a save into a read-only directory did not throw");
    chmod(proofDir.string().c_str(), 0755);
  }

  if (chdir("..")) { std::perror("chdir"); }
  std::string cmd = "rm -rf '" + dir + "'";
  if (std::system(cmd.c_str())) { std::perror("cleanup"); }

  if (failures) { return 1; }
  std::printf("proof_save_readback_test: ok\n");
  return 0;
}
