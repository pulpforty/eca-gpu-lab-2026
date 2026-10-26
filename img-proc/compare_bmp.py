#!/usr/bin/env python3
"""
compare_bmp.py - diff two BMPs written by writeBMP() and say WHERE they differ.

Usage:
    python3 compare_bmp.py out-foo.bmp out-gpu-foo.bmp
    python3 compare_bmp.py out-foo.bmp out-gpu-foo.bmp --tol 1
    python3 compare_bmp.py --all                 # diff every out-X / out-gpu-X pair here

Why this exists
---------------
"My image looks wrong" is not a debuggable statement.  The SHAPE of the error
tells you which bug you have, and this script reports that shape:

    every pixel differs             -> kernel never ran (launch failed, or you
                                       forgot to uncomment the launch), or you
                                       forgot the device->host copy
    only the outer N rows/columns   -> boundary handling.  The CPU substitutes
                                       the CENTRE pixel when the filter hangs
                                       over the edge; it does not zero-pad and
                                       it does not clamp.  Re-read convolution()
    errors in a regular grid        -> block-boundary bug: you are indexing with
                                       threadIdx where you need blockIdx*blockDim
    right/bottom edge strip only    -> missing bounds check; image size is not a
                                       multiple of your block size
    scattered, |diff| == 1          -> float vs double rounding.  Usually benign;
                                       re-run with --tol 1
    one channel / every 3rd byte    -> BGR stride bug (bytes-per-pixel handling)
"""

import sys
import struct
import os
import glob


def read_bmp(path):
    """Return (width, height, bytes_per_pixel, rows) where rows[y] is a bytes
    object holding one row of pixel data (no padding).
    Row 0 is the TOP row (BMP stores bottom-up; we flip on read)."""
    with open(path, 'rb') as fd:
        data = fd.read()
    if data[:2] != b'BM':
        raise ValueError(f"{path}: not a BMP (bad magic)")

    offset = struct.unpack_from('<I', data, 10)[0]
    width = struct.unpack_from('<i', data, 18)[0]
    height = struct.unpack_from('<i', data, 22)[0]
    bpp = struct.unpack_from('<H', data, 28)[0]

    bytes_pp = bpp // 8
    row_bytes = width * bytes_pp
    padding = (4 - row_bytes % 4) % 4
    stride = row_bytes + padding

    rows = [data[offset + r * stride: offset + r * stride + row_bytes]
            for r in range(abs(height))]
    rows.reverse()          # BMP is bottom-up
    return width, abs(height), bytes_pp, rows


def classify(diffs, w, h, n=None, uniform_a=False, uniform_b=False):
    """Given a list of (x, y, channel, a, b), guess the bug class."""
    n = len(diffs) if n is None else n
    total = w * h
    notes = []

    if uniform_b and not uniform_a:
        notes.append("The GPU image is a single uniform colour -> the kernel "
                     "never wrote anything. Check, in this order: (1) is the "
                     "<<<>>> launch actually uncommented? (2) does "
                     "CUDA_CHECK_KERNEL() pass right after it? (3) is the "
                     "cudaMemcpy back to the host present and after the launch? "
                     "(4) is your grid big enough to cover every pixel?")
        return notes

    if n > 0.90 * total:
        notes.append(f"{100.0*n/total:.1f}% of pixels differ -> this is a "
                     "wholesale failure, not an edge case. Suspect the kernel "
                     "never ran, the wrong buffer was copied back, or the "
                     "indexing is completely wrong (e.g. row/column swapped).")
        return notes

    xs = [d[0] for d in diffs]
    ys = [d[1] for d in diffs]

    # Are all the errors within a thin border?
    for border in (1, 2, 3, 5):
        if all(x < border or x >= w - border or y < border or y >= h - border
               for x, y in zip(xs, ys)):
            notes.append(f"ALL errors lie within {border} pixel(s) of the image "
                         f"edge -> boundary handling. The CPU reference uses the "
                         f"CENTRE pixel when the filter overhangs, not zero-padding.")
            break

    # Right / bottom strip only -> missing bounds check
    if xs and min(xs) >= w - 64 and len(set(ys)) > h * 0.5:
        notes.append("Errors confined to a strip on the RIGHT edge -> missing "
                     "bounds check; image width is not a multiple of blockDim.x.")
    if ys and min(ys) >= h - 64 and len(set(xs)) > w * 0.5:
        notes.append("Errors confined to a strip along the BOTTOM -> missing "
                     "bounds check; image height is not a multiple of blockDim.y.")

    # Regular grid spacing -> block indexing bug
    if len(set(xs)) > 4:
        sx = sorted(set(xs))
        gaps = {sx[i + 1] - sx[i] for i in range(len(sx) - 1)}
        if len(gaps) == 1 and gaps != {1}:
            notes.append(f"Errors are spaced regularly every {gaps.pop()} columns "
                         f"-> block-indexing bug (threadIdx used where "
                         f"blockIdx*blockDim+threadIdx was needed).")

    # Magnitude
    mags = [abs(d[3] - d[4]) for d in diffs]
    if mags and max(mags) <= 1:
        notes.append("Max |difference| is 1 -> almost certainly float/double "
                     "rounding, not a logic error. Re-run with --tol 1.")

    if not notes:
        notes.append("No obvious spatial pattern. Look at the first few "
                     "coordinates listed above and check that index arithmetic "
                     "by hand for one pixel.")
    return notes


def compare(path_a, path_b, tol=0, max_report=10):
    wa, ha, ba, ra = read_bmp(path_a)
    wb, hb, bb, rb = read_bmp(path_b)

    print(f"\n{'='*70}")
    print(f"CPU : {os.path.basename(path_a)}  {wa}x{ha}, {ba*8} bpp")
    print(f"GPU : {os.path.basename(path_b)}  {wb}x{hb}, {bb*8} bpp")

    if (wa, ha, ba) != (wb, hb, bb):
        print("!! Geometry differs - cannot compare pixel by pixel.")
        return False

    # Fast path: whole rows that are byte-identical are skipped entirely,
    # so an exact match costs one memcmp per row rather than a Python loop
    # over nine million pixels.
    diffs = []
    ndiff_pixels = 0
    minx, maxx, miny, maxy = wa, -1, ha, -1
    for y in range(ha):
        rowa, rowb = ra[y], rb[y]
        if rowa == rowb:
            continue
        for x in range(wa):
            base = x * ba
            for c in range(ba):
                va, vb = rowa[base + c], rowb[base + c]
                if abs(va - vb) > tol:
                    ndiff_pixels += 1
                    if x < minx: minx = x
                    if x > maxx: maxx = x
                    if y < miny: miny = y
                    if y > maxy: maxy = y
                    if len(diffs) < 200000:      # cap memory on a total mismatch
                        diffs.append((x, y, c, va, vb))
                    break

    # Is the GPU image a single uniform value?  That is the signature of a
    # kernel that never ran over a cudaMemset buffer, and it is by far the
    # most common failure - worth detecting explicitly rather than by
    # counting differing pixels (a dark reference image can mask it).
    uniform_b = len(set(b''.join(rb))) == 1 if rb else False
    uniform_a = len(set(b''.join(ra))) == 1 if ra else False

    total = wa * ha
    if not diffs:
        print(f"MATCH - all {total:,} pixels identical"
              f"{'' if tol == 0 else f' (within tolerance {tol})'}.")
        print('='*70)
        return True

    pct = 100.0 * ndiff_pixels / total
    mags = [abs(d[3] - d[4]) for d in diffs]
    print(f"MISMATCH - {ndiff_pixels:,} of {total:,} pixels differ ({pct:.2f}%)")
    print(f"  max |diff| = {max(mags)},  mean |diff| = {sum(mags)/len(mags):.2f}")
    print(f"  x range {minx}..{maxx}  y range {miny}..{maxy}")
    print(f"\n  first {min(max_report, len(diffs))} differing pixels:")
    print(f"    {'x':>6} {'y':>6} {'ch':>3} {'cpu':>5} {'gpu':>5}")
    for x, y, c, a, b in diffs[:max_report]:
        print(f"    {x:6d} {y:6d} {c:3d} {a:5d} {b:5d}")

    print("\n  diagnosis:")
    for note in classify(diffs, wa, ha, ndiff_pixels, uniform_a, uniform_b):
        print(f"    * {note}")
    print('='*70)
    return False


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    tol = 0
    if '--tol' in sys.argv:
        tol = int(sys.argv[sys.argv.index('--tol') + 1])
        args = [a for a in args if a != str(tol)]

    if '--all' in sys.argv:
        pairs = []
        for cpu in sorted(glob.glob('out-*.bmp')):
            if cpu.startswith('out-gpu-'):
                continue
            gpu = 'out-gpu-' + cpu[len('out-'):]
            if os.path.exists(gpu):
                pairs.append((cpu, gpu))
        if not pairs:
            print("No out-X.bmp / out-gpu-X.bmp pairs found in this directory.")
            print("Run the CPU version and the GPU version first.")
            return 1
        ok = all(compare(a, b, tol) for a, b in pairs)
        print(f"\n{len(pairs)} image(s) compared. {'ALL MATCH' if ok else 'SOME DIFFER'}")
        return 0 if ok else 1

    if len(args) != 2:
        print(__doc__)
        return 1
    return 0 if compare(args[0], args[1], tol) else 1


if __name__ == '__main__':
    sys.exit(main())
