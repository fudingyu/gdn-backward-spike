# -*- coding: utf-8 -*-
"""Toggle parse_special in the finetune tokenizer call.

The fork's `common_tokenize(ctx, text, add_special, parse_special = false)` defaults to
NOT parsing special tokens, so `<|im_start|>` in a chat-formatted corpus is tokenized as
literal character pieces instead of the control token 248045. The serving path parses them,
so training and evaluation see different token streams.
"""
import sys

P = r'C:\MyData\Development\QoderTest\lsa_stage2_gpu\llama.cpp\examples\training\finetune.cpp'
OLD = b'common_tokenize(ctx, params.prompt, true);'
NEW = b'common_tokenize(ctx, params.prompt, true, true);'

mode = sys.argv[1]
b = open(P, 'rb').read()
if mode == 'on':
    assert b.count(OLD) == 1, b.count(OLD)
    b = b.replace(OLD, NEW)
elif mode == 'off':
    assert b.count(NEW) == 1, b.count(NEW)
    b = b.replace(NEW, OLD)
else:
    raise SystemExit('mode must be on|off')
open(P, 'wb').write(b)
print('%s ok bytes=%d crlf=%d' % (mode, len(b), b.count(bytes([13, 10]))))
