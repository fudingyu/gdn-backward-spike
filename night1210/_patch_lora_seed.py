# -*- coding: utf-8 -*-
"""Env-gated LoRA seed switch (default unchanged): LLAMA_TRAIN_LORA_SEED.

The training adapter's A matrix is initialised from a fixed xorshift constant
(0x9E3779B9), so every run is bit-reproducible. That is good for reproducibility but it means a
single run cannot give an error bar. This switch lets a run override the constant; the default
path is byte-for-byte the old behaviour.

File is CRLF; edits are byte-level so the line endings survive.
"""
import sys

P = r'C:\MyData\Development\QoderTest\lsa_stage2_gpu\llama.cpp\src\llama-adapter.cpp'
CRLF = bytes([13, 10])
OLD = b'    uint32_t rng = 0x9E3779B9u;' + CRLF
NEW = (b'    uint32_t rng = 0x9E3779B9u;' + CRLF +
       b'    {   // LLAMA_TRAIN_LORA_SEED=<u32>: override the deterministic init constant (default unchanged)' + CRLF +
       b'        const char * e_lora_seed = getenv("LLAMA_TRAIN_LORA_SEED");' + CRLF +
       b'        if (e_lora_seed != nullptr && e_lora_seed[0] != 0) {' + CRLF +
       b'            rng = (uint32_t) strtoul(e_lora_seed, nullptr, 0);' + CRLF +
       b'            LLAMA_LOG_INFO("%s: LoRA init seed overridden to 0x%08x\\n", __func__, rng);' + CRLF +
       b'        }' + CRLF +
       b'    }' + CRLF)


def main():
    mode = sys.argv[1]
    b = open(P, 'rb').read()
    if mode == 'add':
        assert b.count(OLD) == 1, b.count(OLD)
        assert b'LLAMA_TRAIN_LORA_SEED' not in b
        b = b.replace(OLD, NEW)
    elif mode == 'del':
        assert b.count(NEW) == 1, b.count(NEW)
        b = b.replace(NEW, OLD)
        assert b'LLAMA_TRAIN_LORA_SEED' not in b
    else:
        raise SystemExit('add|del')
    open(P, 'wb').write(b)
    print('%s ok bytes=%d crlf=%d' % (mode, len(b), b.count(CRLF)))


main()
