# -*- coding: utf-8 -*-
"""Insert / remove the dataset-label alignment probe in common/common.cpp.

Byte-level edits with explicit CRLF, so the file's line endings are untouched
(a previous text-mode write silently converted the whole file to LF).
"""
import sys

P = r'C:\MyData\Development\QoderTest\lsa_stage2_gpu\llama.cpp\common\common.cpp'
CRLF = bytes([13, 10])

ANCHOR = CRLF + CRLF + b'    return result;' + CRLF + b'}' + CRLF + CRLF + \
    b'ggml_opt_optimizer_params common_opt_lr_pars'

BS = bytes([92])  # backslash
NLIT = BS + b'n'  # the two chars \n inside a C string literal


def probe():
    return (CRLF + CRLF +
            b'    fprintf(stderr, "DSDBG ntokens=%lld ndata=%lld ne_datapoint=%lld stride=%lld' + NLIT + b'",'
            + CRLF +
            b'            (long long) tokens.size(), (long long) ndata, (long long) ne_datapoint, (long long) stride);'
            + CRLF +
            b'    for (int k = 0; k < 24; ++k) {' + CRLF +
            b'        fprintf(stderr, "DSDBG d[%02d]=%d l[%02d]=%d' + NLIT + b'", k, (int) data[k], k, (int) labels[k]);'
            + CRLF +
            b'    }')


def main():
    mode = sys.argv[1]
    b = open(P, 'rb').read()
    if mode == 'add':
        assert b.count(ANCHOR) == 1, 'anchor count %d' % b.count(ANCHOR)
        assert b'DSDBG' not in b
        b = b.replace(ANCHOR, probe() + ANCHOR)
    elif mode == 'del':
        assert b.count(probe()) == 1, 'probe count %d' % b.count(probe())
        b = b.replace(probe(), b'')
        assert b'DSDBG' not in b
    else:
        raise SystemExit('mode must be add|del')
    open(P, 'wb').write(b)
    print('%s ok, bytes=%d crlf=%d dsdbg=%d' % (mode, len(b), b.count(CRLF), b.count(b'DSDBG')))


main()
