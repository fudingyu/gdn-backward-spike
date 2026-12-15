# -*- coding: utf-8 -*-
"""Insert / remove the GGML_OPT_MASK_PROMPT switch (answer-only loss) in the training dataset.

Byte-level edits; both files are pure CRLF and the script asserts the number of bare LFs does
not change.

Why: the CE is ggml_cross_entropy_loss(outputs, labels) over every position of the window. A
position whose one-hot row is all zero contributes no loss and no gradient, so "supervise only
the assistant answer and its <|im_end|>" is just "leave the label of every other position unset".
In an index-prompt corpus the record's own index is unpredictable by content (4.6 nats/record at
a clean start, ~30% of the stream loss) - pure gradient noise for the answer mapping.

  common/common.cpp          : marks masked labels with -1 (GGML_OPT_MASK_PROMPT=1)
  src/llama-context.cpp      : skips the one-hot write for labels < 0
Default off: without the env var the label stream is byte-identical to the stock build.

Usage: python -I _patch_mask.py add|del
"""
import sys

ROOT = r'C:\MyData\Development\QoderTest\lsa_stage2_gpu\llama.cpp'
P_COMMON = ROOT + r'\common\common.cpp'
P_CTX = ROOT + r'\src\llama-context.cpp'
CRLF = bytes([13, 10])
BARE = bytes([10])


def crlf(*lines):
    return CRLF.join(lines) + CRLF


# ---- common.cpp: build the mask once, apply it to every window's labels ----
C_OLD1 = crlf(b'    llama_token * labels = (llama_token *) ggml_opt_dataset_labels(result)->data;')
C_NEW1 = crlf(
    b'    llama_token * labels = (llama_token *) ggml_opt_dataset_labels(result)->data;',
    b'',
    b'    // GGML_OPT_MASK_PROMPT=1: supervise only the assistant answer and its <|im_end|>. A label of',
    b'    // -1 leaves that position\'s one-hot row all zero, which contributes neither loss nor',
    b'    // gradient (ggml_cross_entropy_loss). The user turn and the record\'s own index are not',
    b'    // predictable by content, so their gradients are noise for the answer mapping. Default off.',
    b'    bool mask_prompt = false;',
    b'    std::vector<int8_t> mask;',
    b'    {',
    b'        const char * e = getenv("GGML_OPT_MASK_PROMPT");',
    b'        if (e != nullptr && e[0] == \'1\') {',
    b'            const char * ea = getenv("GGML_OPT_MASK_ASSISTANT");',
    b'            const char * ee = getenv("GGML_OPT_MASK_END");',
    b'            const llama_token id_asst = ea != nullptr ? (llama_token) atoi(ea) : 74455;',
    b'            const llama_token id_end  = ee != nullptr ? (llama_token) atoi(ee) : 248046;',
    b'            mask_prompt = true;',
    b'            mask.assign(tokens.size(), 0);',
    b'            // mask[p-1] belongs to the label at position p-1, i.e. to token p',
    b'            int st = 0;',
    b'            for (size_t p = 1; p < tokens.size(); ++p) {',
    b'                if (st == 0) {',
    b'                    mask[p - 1] = 1;',
    b'                    if (tokens[p] == id_asst) {',
    b'                        st = 1;',
    b'                    }',
    b'                } else if (st == 1) {',
    b'                    mask[p - 1] = 1;   // the newline after the assistant marker',
    b'                    st = 2;',
    b'                } else {',
    b'                    if (tokens[p] == id_end) {',
    b'                        st = 0;',
    b'                    }',
    b'                }',
    b'            }',
    b'        }',
    b'    }',
)
C_OLD2 = crlf(b'        memcpy(labels + idata*ne_datapoint, tokens.data() + idata*stride + 1, ne_datapoint*sizeof(llama_token));')
C_NEW2 = crlf(
    b'        memcpy(labels + idata*ne_datapoint, tokens.data() + idata*stride + 1, ne_datapoint*sizeof(llama_token));',
    b'        if (mask_prompt) {',
    b'            for (int64_t j = 0; j < ne_datapoint; ++j) {',
    b'                if (mask[idata*stride + j]) {',
    b'                    labels[idata*ne_datapoint + j] = -1;',
    b'                }',
    b'            }',
    b'        }',
)

# ---- llama-context.cpp: skip the one-hot write for masked labels ----
X_OLD = crlf(b'                    GGML_ASSERT(labels_sparse[ilabel] < labels->ne[0]);')
X_NEW = crlf(
    b'                    if (labels_sparse[ilabel] < 0) {',
    b'                        continue;   // GGML_OPT_MASK_PROMPT: not a supervised position',
    b'                    }',
    b'                    GGML_ASSERT(labels_sparse[ilabel] < labels->ne[0]);',
)


def edit(path, pairs, mode):
    b = open(path, 'rb').read()
    bare0 = b.count(BARE) - b.count(CRLF)
    for old, new in pairs:
        if mode == 'add':
            assert b.count(old) == 1, '%s: anchor count %d' % (path[-20:], b.count(old))
            b = b.replace(old, new)
        else:
            assert b.count(new) == 1, '%s: block count %d' % (path[-20:], b.count(new))
            b = b.replace(new, old)
    assert b.count(BARE) - b.count(CRLF) == bare0, 'line-ending style changed'
    open(path, 'wb').write(b)
    print('%s %s ok: bytes=%d mask_refs=%d' % (mode, path.rsplit('\\', 1)[-1], len(b), b.count(b'MASK_PROMPT')))


def main():
    mode = sys.argv[1]
    if mode == 'add':
        edit(P_COMMON, [(C_OLD1, C_NEW1), (C_OLD2, C_NEW2)], 'add')
        edit(P_CTX, [(X_OLD, X_NEW)], 'add')
    elif mode == 'del':
        edit(P_CTX, [(X_OLD, X_NEW)], 'del')
        edit(P_COMMON, [(C_OLD1, C_NEW1), (C_OLD2, C_NEW2)], 'del')
    else:
        raise SystemExit('mode must be add|del')


main()
