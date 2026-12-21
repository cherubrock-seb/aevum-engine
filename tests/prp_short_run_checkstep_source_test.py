#!/usr/bin/env python3
"""Short PRP runs must still get durable (verified) savefiles.

isPrimePRP() writes a verified savefile only when k % checkStep == 0, and checkStep is 1,000,000 for the default blockSize
of 1000.  For an exponent below checkStep that never happens, so the only verified savefile is the one at k = 2 * blockSize
and a single error costs the whole run.  checkStep must be scaled down to about E / 8 (a multiple of logStep, at least
logStep) when it exceeds that.

Checks the source of Gpu::isPrimePRP(), then evaluates the same expression here to confirm the invariants it relies on
(checkStep % logStep == 0, checkStep % blockSize == 0) and that short runs get several checkpoints.
"""
import pathlib
import re
import sys

src = (pathlib.Path(__file__).resolve().parent.parent / "src" / "Gpu.cpp").read_text()
start = src.find("PRPResult Gpu::isPrimePRP(")
end = src.find("LLResult Gpu::isPrimeLL(", start)
if start < 0 or end < 0:
    print("FAIL: Gpu::isPrimePRP not found")
    sys.exit(1)
body = src[start:end]
fail = []

decl = body.find("u32 checkStep = checkStepForErrors(blockSize, nErrors);")
scale = re.search(r"if \(checkStep > E / 8\) \{\s*checkStep = std::max\(logStep, u32\(std::min<u64>\(checkStep, E / 8\) / logStep\) \* logStep\);\s*\}", body)
loop = body.find("while (true)")
if decl < 0:
    fail.append("checkStep is not a mutable u32 initialised from checkStepForErrors")
if not scale:
    fail.append("checkStep is not scaled down for short runs")
elif not (decl < scale.start() < loop):
    fail.append("checkStep scaling is not between its declaration and the main loop")

base = {200: 40_000, 400: 160_000, 500: 200_000, 1000: 1_000_000}
for blockSize, step0 in base.items():
    for logStep in (blockSize * m for m in (5, 10, 20, 40, 100)):
        if logStep % 1000:
            continue
        for nErrors in (0, 1):
            for E in (9689, 86243, 132049, 799999, 1257787, 8_000_000, 9_000_011, 110_000_000):
                step = step0 // 2 if nErrors else step0
                if step % logStep:
                    continue  # rejected by the existing assert before any scaling; not this test's concern
                if step > E // 8:
                    step = max(logStep, (min(step, E // 8) // logStep) * logStep)
                if step % logStep or step % blockSize or step <= 0:
                    fail.append(f"bad checkStep {step} for E={E} block={blockSize} log={logStep}")
                if E >= 8 * logStep and E // step < 4:
                    fail.append(f"only {E // step} verified checkpoints for E={E} block={blockSize} log={logStep}")

if fail:
    for f in fail[:20]:
        print("FAIL:", f)
    sys.exit(1)
print("prp_short_run_checkstep_source_test: ok")
