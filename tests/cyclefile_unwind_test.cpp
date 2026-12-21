// Host-only test: a CycleFile destroyed while an exception unwinds (a WriteError on a full disk, say) keeps the previous
// file and removes the partial name.new; a normal destruction still replaces the file.

#include "CycleFile.h"
#include "File.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <unistd.h>

static int failures = 0;

static void check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
  }
}

static std::string slurp(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

int main() {
  char dirTemplate[] = "cyclefile_unwind_XXXXXX";
  if (!mkdtemp(dirTemplate)) { std::perror("mkdtemp"); return 2; }
  std::string dir = dirTemplate;
  std::string path = dir + "/tune.txt";

  // A completed write replaces the file.
  { CycleFile f{path}; f->write("good\n"); }
  check(slurp(path) == "good\n", "normal write replaces the file");
  check(!std::filesystem::exists(path + ".new"), "no .new left after a normal write");

  // A write that throws part way keeps the previous file and drops the partial one.
  try {
    CycleFile f{path};
    f->write("part");
    throw WriteError{path + ".new"};
  } catch (const WriteError&) {}
  check(slurp(path) == "good\n", "unwound write keeps the previous file");
  check(!std::filesystem::exists(path + ".new"), "unwound write removes the partial .new");

  // A CycleFile created and completed inside a catch block (one exception already in flight) still replaces the file.
  try {
    throw std::runtime_error("outer");
  } catch (const std::exception&) {
    CycleFile f{path};
    f->write("from catch\n");
  }
  check(slurp(path) == "from catch\n", "write completed during an outer exception still replaces the file");

  std::string cmd = "rm -rf '" + dir + "'";
  if (std::system(cmd.c_str())) { std::perror("cleanup"); }

  if (failures) { std::fprintf(stderr, "%d failure(s)\n", failures); return 1; }
  std::puts("cyclefile_unwind_test: ok");
  return 0;
}
