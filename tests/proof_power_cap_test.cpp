// Host-only test: the proof power limit must be the same everywhere.  ProofSet::bestPower() (the default when -proof is
// not given) grew without bound, while the ProofSet constructor threw "Invalid proof power" above 12, so a default run at
// E >= 3.84e9 (where bestPower reaches 13) could not start.  The limit is now 13 in bestPower, the constructor and canDo,
// matching gpuowl; tests/proof_power_cap_source_test.py checks that the -proof parser agrees.

#include "Proof.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <unistd.h>

static int failures = 0;

static void check(bool ok, const char* what, u64 E, u32 power) {
  if (!ok) {
    std::fprintf(stderr, "FAIL E=%llu power=%u: %s\n", (unsigned long long) E, power, what);
    ++failures;
  }
}

static bool constructs(u64 E, u32 power) {
  try {
    ProofSet ps{E, power};
    return ps.power == power && ps.next(0) > 0;
  } catch (...) {
    return false;
  }
}

int main() {
  char dirTemplate[] = "proof_power_cap_XXXXXX";
  if (!mkdtemp(dirTemplate)) { std::perror("mkdtemp"); return 2; }
  std::string dir = dirTemplate;
  if (chdir(dir.c_str())) { std::perror("chdir"); return 2; }

  // bestPower is monotonic, reaches 13 and stays there.
  u32 prev = 0;
  for (u64 E : {u64(60'000'001), u64(240'000'007), u64(960'000'011), u64(3'840'000'017), u64(4'300'000'013),
                u64(15'360'000'001), u64(100'000'000'003), u64(1'000'000'000'039)}) {
    u32 p = ProofSet::bestPower(E);
    check(p >= prev, "bestPower is not monotonic", E, p);
    check(p <= 13, "bestPower exceeds 13", E, p);
    prev = p;
  }
  check(ProofSet::bestPower(3'840'000'017) == 13, "bestPower is not 13 at 3.84e9", 3'840'000'017, ProofSet::bestPower(3'840'000'017));
  check(ProofSet::bestPower(1'000'000'000'039) == 13, "bestPower is not capped at 13", 1'000'000'000'039,
        ProofSet::bestPower(1'000'000'000'039));

  // Every power bestPower can return is accepted by ProofSet; 14 is not.
  const u64 E = 110503;
  for (u32 power = 1; power <= 13; ++power) { check(constructs(E, power), "ProofSet rejects a valid power", E, power); }
  check(!constructs(E, 14), "ProofSet accepts power 14", E, 14);
  // effectivePower goes through canDo, which asserts the same range; with no residues on disk power 13 is still valid at k=0.
  check(ProofSet::effectivePower(E, 13, 0) == 13, "effectivePower does not keep power 13 at k=0", E, 13);

  if (chdir("..")) { std::perror("chdir"); }
  std::string cmd = "rm -rf '" + dir + "'";
  if (std::system(cmd.c_str())) { std::perror("cleanup"); }

  if (failures) { return 1; }
  std::printf("proof_power_cap_test: ok\n");
  return 0;
}
