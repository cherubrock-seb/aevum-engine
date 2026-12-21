// Host-only test: Saver::load() must reject a savefile whose header names a different exponent before that exponent sizes
// the residue read.  A huge header exponent would otherwise ask for a multi-GB allocation, and the std::bad_alloc (or
// length_error) escapes load() instead of taking the "move the bad file aside, use the previous savefile" path.

#include "Saver.h"
#include "File.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <unistd.h>

namespace fs = std::filesystem;

static int failures = 0;

static void check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
  }
}

static void writeRaw(const fs::path& path, const std::string& header) {
  FILE* f = std::fopen(path.string().c_str(), "wb");
  if (!f) { std::perror("fopen"); std::exit(2); }
  std::fputs(header.c_str(), f);
  // A few junk bytes standing in for the residue; the header must be rejected before they are read.
  std::fputs("0123456789abcdef", f);
  std::fclose(f);
}

int main() {
  char dirTemplate[] = "saver_header_exponent_XXXXXX";
  if (!mkdtemp(dirTemplate)) { std::perror("mkdtemp"); return 2; }
  std::string dir = dirTemplate;
  if (chdir(dir.c_str())) { std::perror("chdir"); return 2; }

  const u64 E = 9689;

  // 2^37 - 96 makes nWords() exactly 2^32 - 1, i.e. a 16 GB read; 9697 is a plausible but wrong exponent.
  for (u64 badE : {u64(137438953376), u64(9697)}) {
    std::string b = std::to_string(badE);
    {
      Saver<PRPState> saver{E, 1000, 10};
      saver.save(PRPState{E, 2000, 1000, 0x1234, makeWords(E, 1), 0, 1.5});
      fs::path bad = fs::path(std::to_string(E)) / (std::to_string(E) + "-000004000.prp");
      writeRaw(bad, "OWL PRP 13 N=1*2^" + b + "-1 k=4000 block=1000 res64=0000000000005678 err=0 time=2\n");

      PRPState s{};
      try {
        s = saver.load();
      } catch (const std::exception& e) {
        std::fprintf(stderr, "PRP load threw %s\n", e.what());
      } catch (...) {
        std::fprintf(stderr, "PRP load threw\n");
      }
      check(s.exponent == E && s.k == 2000 && s.res64 == 0x1234, "PRP v13: did not fall back to the previous savefile");
      check(fs::exists(bad.string() + ".bad"), "PRP v13: bad savefile not moved aside");

      // Same through the v12 header.
      writeRaw(bad, "OWL PRP 12 " + b + " 4000 1000 0000000000005678 0 12345\n");
      s = {};
      try { s = saver.load(); } catch (...) { std::fprintf(stderr, "PRP v12 load threw\n"); }
      check(s.exponent == E && s.k == 2000, "PRP v12: did not fall back to the previous savefile");
      Saver<PRPState>::clear(E);
    }
    {
      Saver<LLState> saver{E, 1000, 10};
      saver.save(LLState{E, 2000, makeWords(E, 4), 1.5});
      fs::path bad = fs::path("ll-" + std::to_string(E)) / (std::to_string(E) + "-000004000.ll");
      writeRaw(bad, "OWL LL 13 N=1*2^" + b + "-1 k=4000 time=2\n");
      LLState s{};
      try { s = saver.load(); } catch (...) { std::fprintf(stderr, "LL v13 load threw\n"); }
      check(s.exponent == E && s.k == 2000, "LL v13: did not fall back to the previous savefile");

      writeRaw(bad, "OWL LL 1 E=" + b + " k=4000 CRC=12345\n");
      s = {};
      try { s = saver.load(); } catch (...) { std::fprintf(stderr, "LL v1 load threw\n"); }
      check(s.exponent == E && s.k == 2000, "LL v1: did not fall back to the previous savefile");
      Saver<LLState>::clear(E);
    }
  }

  if (chdir("..")) { std::perror("chdir"); }
  std::string cmd = "rm -rf '" + dir + "'";
  if (std::system(cmd.c_str())) { std::perror("cleanup"); }

  if (failures) { return 1; }
  std::printf("saver_header_exponent_test: ok\n");
  return 0;
}
