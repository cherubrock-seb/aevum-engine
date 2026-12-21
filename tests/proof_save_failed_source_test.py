#!/usr/bin/env python3
"""A proof residue that cannot be written must stop the PRP test.

ProofSet::save() runs on the Background thread, which logs and swallows exceptions, so a failed proof point used to leave a
hole in the proof set while the test ran on (and the next checkpoints were written past it).  isPrimePRP() must catch the
failure into Gpu::proofSaveFailed, skip every checkpoint queued after it, and throw at the next check/log point and before
building the proof, so a restart resumes from a checkpoint before the missing residue.
"""
import pathlib
import re
import sys

root = pathlib.Path(__file__).resolve().parent.parent
src = (root / "src" / "Gpu.cpp").read_text()
hdr = (root / "src" / "Gpu.h").read_text()
start = src.find("PRPResult Gpu::isPrimePRP(")
end = src.find("LLResult Gpu::isPrimeLL(", start)
if start < 0 or end < 0:
    print("FAIL: Gpu::isPrimePRP not found")
    sys.exit(1)
body = src[start:end]
fail = []

if not re.search(r"std::atomic<bool> proofSaveFailed\{false\};", hdr):
    fail.append("Gpu has no std::atomic<bool> proofSaveFailed")
if not re.search(r"try \{\s*ProofSet::save\(E, power, k, [^;]*\);\s*\} catch \(const FileError&\) \{\s*proofSaveFailed = true;", body):
    fail.append("the background proof save does not record a failure in proofSaveFailed")
if len(re.findall(r"\(\*background\)\(\[[^\]]*\] \{\s*if \(proofSaveFailed\) \{ return; \}\s*getSaver\(\)->save", body)) != 2:
    fail.append("queued checkpoint saves (verified and unverified) are not skipped after a proof save failure")
if not re.search(r"if \(proofSaveFailed\) \{ throw \"proof residue write failed\"; \}\s*\n\s*if \(!doCheck\)", body):
    fail.append("the main loop does not stop after a proof save failure")
if not re.search(r"background->waitEmpty\(\);\s*if \(proofSaveFailed\) \{ throw \"proof residue write failed\"; \}\s*try \{\s*proofFile = saveProof", body):
    fail.append("the proof is built without checking for a failed proof save")

if fail:
    for f in fail:
        print("FAIL:", f)
    sys.exit(1)
print("proof_save_failed_source_test: ok")
