#!/usr/bin/env python3
"""A savefile's blockSize must be validated before it is used.

blockSize is read from the plain-text savefile header, which the v12/v13 CRC does not cover.  Release builds use -DNDEBUG,
so baseCheckStep()'s old "assert(false); return 0;" let an unknown value through as checkStep == 0, and "k % checkStep"
then divides by zero.  Gpu::loadPRP() must reject an unknown blockSize before writeState() and fall back to the previous
savefile, and baseCheckStep() must throw rather than return 0.
"""
import pathlib
import re
import sys

src = (pathlib.Path(__file__).resolve().parent.parent / "src" / "Gpu.cpp").read_text()
fail = []

m = re.search(r"u32 baseCheckStep\(u32 blockSize\) \{(.*?)\n\}", src, re.S)
if not m:
    fail.append("baseCheckStep not found")
else:
    default = m.group(1).split("default:", 1)[-1]
    if "return 0" in default or "throw" not in default:
        fail.append("baseCheckStep's default arm does not throw")

m = re.search(r"bool isValidBlockSize\(u32 blockSize\) \{(.*?)\n\}", src, re.S)
if not m:
    fail.append("isValidBlockSize not found")
else:
    sizes = sorted(int(x) for x in re.findall(r"blockSize == (\d+)", m.group(1)))
    cases = sorted(int(x) for x in re.findall(r"case (\d+):", src[src.find("u32 baseCheckStep("):][:400]))
    if sizes != cases:
        fail.append(f"isValidBlockSize accepts {sizes} but baseCheckStep knows {cases}")

start = src.find("PRPState Gpu::loadPRP(")
end = src.find("\n}\n", start)
body = src[start:end] if start >= 0 else ""
check = body.find("isValidBlockSize(state.blockSize)")
write = body.find("writeState(state.k, state.check, state.blockSize)")
if check < 0 or write < 0 or check > write:
    fail.append("loadPRP does not validate state.blockSize before writeState()")
elif not re.search(r"if \(!isValidBlockSize\(state\.blockSize\)\) \{.{0,200}?continue;", body, re.S):
    fail.append("loadPRP does not move on to the previous savefile on a bad blockSize")

if fail:
    for f in fail:
        print("FAIL:", f)
    sys.exit(1)
print("savefile_blocksize_source_test: ok")
