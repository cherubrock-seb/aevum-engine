#!/usr/bin/env python3
"""The -proof <power> parser must accept exactly the powers ProofSet accepts.

Args.cpp capped -proof at 12 while gpuowl's ProofSet (and, after this fix, Aevum's) accepts 13, and bestPower() picks 13
for very large exponents by itself.  Checks that the parser's bound, its error message and ProofSet's bound agree.
"""
import pathlib
import re
import sys

root = pathlib.Path(__file__).resolve().parent.parent
args = (root / "src" / "Args.cpp").read_text()
proof = (root / "src" / "Proof.cpp").read_text()
fail = []

m = re.search(r'key == "-proof"\) \{(.*?)proofPow = power;', args, re.S)
ctor = re.search(r"if \(power <= 0 \|\| power > (\d+)\) \{\s*log\(\"Invalid proof power", proof)
cando = re.search(r"assert\(power > 0 && power <= (\d+)\);\s*return ProofSet\{E, power\}\.isValidTo", proof)
best = re.search(r"u32 ProofSet::bestPower\(u64 E\) \{.*?if \(power > (\d+)\) power = \1;", proof, re.S)
if not (m and ctor and cando and best):
    fail.append("could not find the -proof parser, the ProofSet constructor check, canDo or the bestPower cap")
else:
    limit = int(ctor.group(1))
    parser = re.search(r"power > (\d+)\)", m.group(1))
    msg = re.search(r"-proof expects <power> 1-(\d+)", m.group(1))
    for name, got in (("-proof parser", parser), ("-proof message", msg), ("canDo", cando), ("bestPower", best)):
        if not got or int(got.group(1)) != limit:
            fail.append(f"{name} limit {got.group(1) if got else '?'} differs from ProofSet's {limit}")

if fail:
    for f in fail:
        print("FAIL:", f)
    sys.exit(1)
print("proof_power_cap_source_test: ok")
