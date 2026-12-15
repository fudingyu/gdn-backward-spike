# -*- coding: utf-8 -*-
"""Offline test of the source-restore path (12-13 review, v2).

v1 showed the documented chain breaks at its first link: `_patch_gradraw_move2.py del` looks for
an end marker that its own `add` does not produce.  Two more edits in ggml-opt.cpp have no script
at all (the GRAD_RAW_DBG diagnostic and the whole GGML_OPT_GRAD_ELEMS block).

So this does not replay the scripts.  It strips every patch block by its markers on COPIES of the
five patched files in a temporary directory (the real tree is not touched) and compares the result
byte for byte with the pristine backups in recover/.  Identical means "copy the five backups over"
is an exact restore and nothing unrecorded is hiding in these files.

usage: python -I night1210/_review_restore_test.py
"""
import hashlib
import os
import shutil
import sys
import tempfile

FORK = r'C:\MyData\Development\QoderTest\lsa_stage2_gpu\llama.cpp'
HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
NL = bytes([10])

# patched file  ->  pristine backup (relative to the project)
FILES = [
    ('ggml/src/ggml-opt.cpp', 'recover/ggml-opt.cpp.before-tokce'),
    ('src/llama-adapter.cpp', 'recover/llama-adapter.cpp.before-gradaudit'),
    ('src/llama-context.cpp', 'recover/llama-context.cpp.before-ctxpad'),
    ('common/common.cpp', 'recover/common.cpp.before-datasetdbg'),
    ('examples/training/finetune.cpp', 'recover/finetune.cpp.before-parse-special'),
]


def md5(b):
    return hashlib.md5(b).hexdigest()[:12]


def cut(b, start, end, label, swallow_after=0):
    """remove b[start:end) and report; start / end are byte strings that must occur once"""
    assert b.count(start) == 1, '%s: start marker count %d' % (label, b.count(start))
    s = b.find(start)
    e = b.find(end, s)
    assert e > s, '%s: end marker not found after start' % label
    e += len(end) + swallow_after
    print('   %-28s removed %6d bytes at %d' % (label, e - s, s))
    return b[:s] + b[e:]


def load_script(name):
    """exec a patch script as a library (its trailing main() is trapped) and return its namespace"""
    src = open(os.path.join(HERE, name), encoding='utf-8').read()
    ns = {'__name__': '_lib', '__file__': os.path.join(HERE, name)}
    old = sys.argv
    sys.argv = [name, 'library-mode']
    try:
        exec(compile(src, name, 'exec'), ns)
    except SystemExit:
        pass   # "mode must be add|del" raised by the script's own main()
    finally:
        sys.argv = old
    return ns


def strip(root):
    """remove every patch from the sandbox copies"""
    # ---- ggml-opt.cpp (LF) ----
    p = os.path.join(root, 'ggml', 'src', 'ggml-opt.cpp')
    b = open(p, 'rb').read()
    # moved GRAD_RAW block incl. the GRAD_RAW_DBG diagnostic nested in it; its wrapper ends with
    # an inner "        }" then the outer "    }"; add also inserted one blank line after it
    # the block runs from its comment to the end of its last fprintf line, then the inner and the
    # outer closing brace and the blank line the move patch inserted after it
    s = b.find(b'    // GGML_OPT_GRAD_RAW="<dir>')
    assert s > 0
    last = b'        fprintf(stderr, "GRAD_RAW dumped=%lld dir=%s' + bytes([92]) + b'n", (long long) n_dumped, rdir.c_str());' + NL
    e = b.find(last, s)
    assert e > s
    e += len(last)
    tail = b'        }' + NL + b'    }' + NL + NL
    assert b[e:e + len(tail)] == tail, b[e:e + 40]
    print('   %-28s removed %6d bytes at %d' % ('GRAD_RAW (moved)', e + len(tail) - s, s))
    b = b[:s] + b[e + len(tail):]
    # the GGML_OPT_GRAD_ELEMS block sits right before the second "Debug probe" comment
    s = b.find(b'    // GGML_OPT_GRAD_ELEMS=')
    e = b.find(b'    // Debug probe: read back a slice of the logits', s)
    assert 0 < s < e
    print('   %-28s removed %6d bytes at %d' % ('GRAD_ELEMS', e - s, s))
    b = b[:s] + NL + b[e:]
    open(p, 'wb').write(b)
    tokce = load_script('_patch_tokce.py')
    assert b.count(tokce['BLOCK']) == 1, b.count(tokce['BLOCK'])
    b = b.replace(tokce['BLOCK'], b'')
    # the TOKCE block began with its own empty line; dropping it leaves one blank line too many
    assert b.count(b'    result->loss.push_back(loss);' + NL + NL + NL) == 1
    b = b.replace(b'    result->loss.push_back(loss);' + NL + NL + NL,
                  b'    result->loss.push_back(loss);' + NL + NL)
    print('   %-28s removed %6d bytes' % ('TOKCE', len(tokce['BLOCK'])))
    # (the stock file itself names other GGML_OPT_* variables, so only the two patch markers are checked)
    assert b'GGML_OPT_TOKCE' not in b and b'GRAD_RAW' not in b and b'GRAD_ELEM' not in b
    open(p, 'wb').write(b)

    # ---- the other four: the existing reverse edits, pointed at the sandbox ----
    ga = load_script('_patch_gradaudit.py')
    ga['edit'](os.path.join(root, 'src', 'llama-adapter.cpp'), ga['AD_OLD'], ga['AD_NEW'], 'del', True)
    ga['edit'](os.path.join(root, 'src', 'llama-adapter.cpp'), ga['AD_INC_OLD'], ga['AD_INC_NEW'], 'del', True)
    mk = load_script('_patch_mask.py')
    mk['edit'](os.path.join(root, 'src', 'llama-context.cpp'), [(mk['X_OLD'], mk['X_NEW'])], 'del')
    mk['edit'](os.path.join(root, 'common', 'common.cpp'), [(mk['C_OLD1'], mk['C_NEW1']), (mk['C_OLD2'], mk['C_NEW2'])], 'del')
    cp = load_script('_patch_ctxpad.py')
    pc = os.path.join(root, 'src', 'llama-context.cpp')
    b = open(pc, 'rb').read()
    new_a = mk['CRLF'].join(cp['NEW_A_LINES'])
    assert b.count(new_a) == 1 and b.count(cp['NEW_B']) == 1
    b = b.replace(new_a, cp['OLD_A']).replace(cp['NEW_B'], cp['OLD_B'])
    open(pc, 'wb').write(b)
    ps = load_script('_patch_parse_special.py')
    pf = os.path.join(root, 'examples', 'training', 'finetune.cpp')
    b = open(pf, 'rb').read()
    assert b.count(ps['NEW']) == 1
    open(pf, 'wb').write(b.replace(ps['NEW'], ps['OLD']))


def state(root):
    return {rel: open(os.path.join(root, rel.replace('/', os.sep)), 'rb').read() for rel, _ in FILES}


def main():
    pristine = {rel: open(os.path.join(PROJ, bk.replace('/', os.sep)), 'rb').read() for rel, bk in FILES}
    root = tempfile.mkdtemp(prefix='zcode_restore_test_').replace(chr(92), '/')
    ok_all = True
    try:
        for rel, _ in FILES:
            dst = os.path.join(root, rel.replace('/', os.sep))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copyfile(os.path.join(FORK, rel.replace('/', os.sep)), dst)
        print('sandbox:', root)
        strip(root)
        after = state(root)
        for rel, _ in FILES:
            a, b = after[rel], pristine[rel]
            same = a == b
            ok_all = ok_all and same
            print('   %-28s %s  stripped=%s (%d bytes)  backup=%s (%d bytes)' % (
                rel, 'IDENTICAL ' if same else 'DIFFERENT  ', md5(a), len(a), md5(b), len(b)))
            if not same:
                i = 0
                while i < min(len(a), len(b)) and a[i] == b[i]:
                    i += 1
                print('      first difference at byte %d, size difference %d' % (i, len(a) - len(b)))
                for src, tag in ((a, 'stripped'), (b, 'backup')):
                    seg = src[max(0, i - 60):i + 120].decode('utf-8', 'replace')
                    print('      %s: %r' % (tag, seg))
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print('=> %s' % ('ALL FIVE FILES RETURN TO THE PRISTINE BACKUPS BYTE FOR BYTE' if ok_all
                     else 'THE STRIPPED FILES DO NOT MATCH THE BACKUPS'))


if __name__ == '__main__':
    main()
