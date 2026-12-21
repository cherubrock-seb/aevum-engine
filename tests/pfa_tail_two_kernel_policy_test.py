#!/usr/bin/env python3
"""Native PFA tailSquare must run as two kernels (TAIL_KERNELS 1 or 3).

The PFA tailSquare kernels ignore SINGLE_KERNEL: group g squares the line pair
(b, WIDTH-b), b = g % (WIDTH/2-1) + 1, of Good-Thomas row g / (WIDTH/2-1), and
tailSquareZero squares lines 0 and WIDTH/2 of every row.  This test models the
host's launch sizes for every TAIL_KERNELS mode, shows that the one-kernel
modes run groups past the last row and never square the zero lines, and checks
that Gpu.cpp turns a one-kernel request into the two-kernel mode of the same
width before the kernels are built.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
gpu = (ROOT / "src/Gpu.cpp").read_text()
tail = (ROOT / "src/cl/tailsquare.cl").read_text()


def tail_square_groups(H, pfa, single_wide, single_kernel):
    """Workgroups launched for tailSquare{GF31,GF61}, from the K(...) sizes in Gpu.cpp.

    Global sizes there are in units of G_H work-items per line; a single-wide
    group is G_H work-items and a double-wide group is 2*G_H, so both reduce
    to a count of line pairs.
    """
    if not single_wide and not single_kernel:
        return H // 2 - pfa        # hN/nH - SMALL_H/nH*2*pfa items, 2*G_H per group
    if not single_wide:
        return H // 2              # hN/nH items, 2*G_H per group
    if not single_kernel:
        return H // 2 - pfa        # hN/nH/2 - SMALL_H/nH*pfa items, G_H per group
    return H // 2                  # hN/nH/2 items, G_H per group


def pfa_lines(width, pfa, groups, zero_kernel):
    """Lines touched by the PFA main kernel's groups (and the zero kernel, if launched)."""
    per_row = width // 2 - 1
    touched = []
    for g in range(groups):
        row = g // per_row
        b = g - row * per_row + 1
        touched += [row * width + b, row * width + (width - b)]
    if zero_kernel:
        for which in range(2 * pfa):
            row, upper = which >> 1, which & 1
            touched.append(row * width + (width // 2 if upper else 0))
    return touched


for pfa in (3, 7, 9):
    for width in (256, 512, 1024, 4096):
        H = pfa * width
        for mode in range(4):
            single_wide, single_kernel = mode < 2, (mode & 1) == 0
            groups = tail_square_groups(H, pfa, single_wide, single_kernel)
            lines = pfa_lines(width, pfa, groups, zero_kernel=not single_kernel)
            exact = sorted(lines) == list(range(H))
            if single_kernel:
                # The bug: H/2 groups is pfa more than the pfa*(WIDTH/2-1) pairs there are,
                # so the last groups compute row == pfa (lines >= H) and lines 0, WIDTH/2 are skipped.
                assert not exact and max(lines) >= H, (pfa, width, mode)
                assert 0 not in lines, (pfa, width, mode)
            else:
                assert exact, (pfa, width, mode)

# The kernels still take the PFA mapping ahead of SINGLE_KERNEL; if that ever changes this test
# (and the host override) should be revisited.
def pfa_branches_ahead_of_single_kernel(src):
    lines, count = src.splitlines(), 0
    for i, line in enumerate(lines):
        if line.strip() != "#if PFA_RADIX":
            continue
        j = i + 1
        while not lines[j].lstrip().startswith("#"):
            j += 1
        if lines[j].strip() == "#elif SINGLE_KERNEL" and \
           any("const u32 per_row = WIDTH / 2u - 1u;" in l for l in lines[i + 1:j]):
            count += 1
    return count


# Single- and double-wide tailSquareGF31 and tailSquareGF61, and the single-wide FP32 tailSquare.
assert pfa_branches_ahead_of_single_kernel(tail) == 5, pfa_branches_ahead_of_single_kernel(tail)

# Host override: a one-kernel request keeps its width and becomes the two-kernel mode.
guard = gpu.index("if (fft.isPfa() && tail_single_kernel) {")
body = gpu[guard:gpu.index("}", guard)]
assert "const u32 twoKernels = tail_single_wide ? 1 : 3;" in body
assert "tail_single_kernel = false;" in body
assert 'config["TAIL_KERNELS"] = std::to_string(twoKernels);' in body
assert "tail_single_wide =" not in body

# It runs after every way TAIL_KERNELS is parsed and before the kernels are declared.
assert gpu.index('if (k == "TAIL_KERNELS") {') < guard
assert guard < gpu.index("K(ktailSquareGF31,")
# The FFT323161 PFA9 rule (single-wide, two kernels) is stricter and still applies afterwards.
assert guard < gpu.index("if (fft.shape.fft_type == FFT323161 && fft.isPfa() &&")

print("Aevum native PFA two-kernel tailSquare policy test passed")
