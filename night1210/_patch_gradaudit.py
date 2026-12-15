# -*- coding: utf-8 -*-
"""Two default-off switches for the finite-difference gradient audit.

1) src/llama-adapter.cpp   LLAMA_TRAIN_INIT_LORA=<path>
   Start the TRAINING adapter from a saved adapter (same rank and targets) instead of random A /
   zero B. An applied adapter (GGML_FT_APPLY_LORA) cannot serve the audit: it is applied, not
   trained, so its tensors are not graph parameters and have no gradient. This lives in the
   library because `struct llama_adapter_lora` is opaque in llama.h (examples cannot touch ab_map).

2) ggml/src/ggml-opt.cpp   GGML_OPT_GRAD_RAW="<dir>|<substr>,<substr>,..."
   Write the backward gradient and the value of every F32 parameter whose name contains one of the
   substrings to <dir>/<name>.grad.f32 / .param.f32 (row-major f32). grad_audit.py perturbs a layer
   group along its own gradient in the adapter file and reruns the forward: (L+ - L-) / (2 t |g|^2)
   is an independent reference for the backward pass. The existing CPU-vs-Vulkan comparison cannot
   detect an error shared by both backends (same graph).

Byte-level edits. llama-adapter.cpp is CRLF-only, ggml-opt.cpp is LF-only (both asserted).
Usage: python -I _patch_gradaudit.py add|del
"""
import sys

ROOT = r'C:\MyData\Development\QoderTest\lsa_stage2_gpu\llama.cpp'
P_AD = ROOT + r'\src\llama-adapter.cpp'
P_OPT = ROOT + r'\ggml\src\ggml-opt.cpp'
CRLF = bytes([13, 10])


def block(*lines):
    return bytes([10]).join(lines) + bytes([10])


def cblock(*lines):
    """same, with CRLF endings (the adapter source file has no bare LF)"""
    out = b''
    for ln in lines:
        out += ln.replace(bytes([10]), CRLF) + CRLF
    return out


def edit(path, old, new, mode, crlf):
    b = open(path, 'rb').read()
    n_crlf = b.count(CRLF)
    n_lf = b.count(bytes([10])) - n_crlf
    assert (n_lf == 0) if crlf else (n_crlf == 0), 'unexpected line endings in ' + path
    if mode == 'add':
        if b.count(new) == 1:
            print('add %s: already applied' % path.rsplit('\\', 1)[-1])
            return
        assert b.count(old) == 1, '%s: anchor count %d' % (path[-16:], b.count(old))
        b = b.replace(old, new)
    else:
        assert b.count(new) == 1, '%s: block count %d' % (path[-16:], b.count(new))
        b = b.replace(new, old)
    if crlf:
        assert b.count(bytes([10])) - b.count(CRLF) == 0, 'introduced a bare LF'
    else:
        assert b.count(CRLF) == 0, 'introduced a CRLF'
    open(path, 'wb').write(b)
    print('%s %s ok: bytes=%d' % (mode, path.rsplit('\\', 1)[-1], len(b)))


# ---- llama-adapter.cpp (CRLF): cblock() terminates every line with \r\n ----
AD_INC_OLD = b'#include <cerrno>\r\n'
AD_INC_NEW = b'#include <cerrno>\r\n#include <cstdlib>\r\n'

AD_OLD = b'    model->loras.insert(adapter);\r\n'
AD_NEW = cblock(
    b'    // LLAMA_TRAIN_INIT_LORA=<path>: start the training adapter from a saved one (same rank and',
    b'    // targets) instead of random A / zero B. An applied adapter cannot serve the finite-',
    b'    // difference gradient audit: it is applied, not trained, so its tensors are not graph',
    b'    // parameters and have no gradient. Default off: no env var, no change.',
    b'    {',
    b'        const char * e_init = ::getenv("LLAMA_TRAIN_INIT_LORA");',
    b'        if (e_init != nullptr && e_init[0] != 0) {',
    b"            llama_adapter_lora * init_lora = llama_adapter_lora_init(model, e_init);",
    b'            if (init_lora == nullptr) {',
    b"                LLAMA_LOG_ERROR(\"%s: failed to load init adapter '%s'\\n\", __func__, e_init);",
    b'                llama_adapter_lora_free(adapter);',
    b'                return nullptr;',
    b'            }',
    b'            size_t n_copied = 0;',
    b'            std::vector<float> buf;',
    b'            for (auto & kv : adapter->ab_map) {',
    b'                auto it = init_lora->ab_map.find(kv.first);',
    b'                if (it == init_lora->ab_map.end()) {',
    b'                    continue;',
    b'                }',
    b'                ggml_tensor * dst[2] = { kv.second.a, kv.second.b };',
    b'                ggml_tensor * src[2] = { it->second.a, it->second.b };',
    b'                bool same = true;',
    b'                for (int j = 0; j < 2; ++j) {',
    b'                    same = same && ggml_are_same_shape(dst[j], src[j]);',
    b'                }',
    b'                if (!same) {',
    b'                    continue;',
    b'                }',
    b'                for (int j = 0; j < 2; ++j) {',
    b'                    buf.resize(ggml_nelements(src[j]));',
    b'                    ggml_backend_tensor_get(src[j], buf.data(), 0, buf.size()*sizeof(float));',
    b'                    ggml_backend_tensor_set(dst[j], buf.data(), 0, buf.size()*sizeof(float));',
    b'                }',
    b'                n_copied++;',
    b'            }',
    b"            LLAMA_LOG_INFO(\"%s: training LoRA initialised from '%s' (%zu of %zu weights)\\n\", __func__,",
    b'                    e_init, n_copied, adapter->ab_map.size());',
    b'            llama_adapter_lora_free(init_lora);',
    b'        }',
    b'    }',
    b'',
) + AD_OLD

# ---- ggml-opt.cpp (LF) ----
OP_OLD = block(b'    // Debug probe: read back a slice of the logits. CE reporting exactly ln(n_vocab) means the')
OP_NEW = block(
    b'    // GGML_OPT_GRAD_RAW="<dir>|<substr>,<substr>,...": write the gradient and the value of every',
    b'    // F32 parameter whose name contains one of the substrings as raw little-endian f32 to',
    b'    // <dir>/<name>.grad.f32 and <dir>/<name>.param.f32 (row-major, ggml element order), so the',
    b'    // finite-difference audit can perturb a whole layer group along its own backward gradient.',
    b'    // Default off, no effect otherwise.',
    b'    static const char * grad_raw = getenv("GGML_OPT_GRAD_RAW");',
    b'    if (grad_raw != nullptr && grad_raw[0] != 0 && opt_ctx->allocated_graph_copy != nullptr) {',
    b'        struct ggml_cgraph * gg = opt_ctx->allocated_graph_copy;',
    b'        const std::string sr(grad_raw);',
    b'        const size_t bar = sr.find(\'|\');',
    b'        const std::string rdir = sr.substr(0, bar);',
    b'        std::vector<std::string> subs;',
    b'        for (size_t p2 = (bar == std::string::npos ? sr.size() : bar + 1); p2 <= sr.size();) {',
    b'            size_t c2 = sr.find(\',\', p2);',
    b'            if (c2 == std::string::npos) {',
    b'                c2 = sr.size();',
    b'            }',
    b'            if (c2 > p2) {',
    b'                subs.push_back(sr.substr(p2, c2 - p2));',
    b'            }',
    b'            p2 = c2 + 1;',
    b'        }',
    b'        int64_t n_dumped = 0;',
    b'        std::vector<char> buf;',
    b'        for (int i = 0; i < gg->n_nodes; ++i) {',
    b'            struct ggml_tensor * t = gg->nodes[i];',
    b'            if (!(t->flags & GGML_TENSOR_FLAG_PARAM) || t->type != GGML_TYPE_F32 ||',
    b'                    !ggml_is_contiguous(t) || t->data == nullptr) {',
    b'                continue;',
    b'            }',
    b'            bool hit = subs.empty();',
    b'            for (const std::string & s2 : subs) {',
    b'                if (strstr(t->name, s2.c_str()) != nullptr) {',
    b'                    hit = true;',
    b'                    break;',
    b'                }',
    b'            }',
    b'            if (!hit) {',
    b'                continue;',
    b'            }',
    b'            struct ggml_tensor * g = ggml_graph_get_grad(gg, t);',
    b'            if (g == nullptr || g->data == nullptr || g->type != GGML_TYPE_F32 ||',
    b'                    !ggml_is_contiguous(g) || ggml_nelements(g) != ggml_nelements(t)) {',
    b'                continue;',
    b'            }',
    b'            buf.resize(ggml_nbytes(t));',
    b'            ggml_backend_tensor_get(g, buf.data(), 0, ggml_nbytes(g));',
    b'            FILE * fr = ggml_fopen((rdir + "/" + t->name + ".grad.f32").c_str(), "wb");',
    b'            if (fr != nullptr) {',
    b'                fwrite(buf.data(), 1, ggml_nbytes(g), fr);',
    b'                fclose(fr);',
    b'            }',
    b'            ggml_backend_tensor_get(t, buf.data(), 0, ggml_nbytes(t));',
    b'            fr = ggml_fopen((rdir + "/" + t->name + ".param.f32").c_str(), "wb");',
    b'            if (fr != nullptr) {',
    b'                fwrite(buf.data(), 1, ggml_nbytes(t), fr);',
    b'                fclose(fr);',
    b'            }',
    b'            n_dumped++;',
    b'        }',
    b'        fprintf(stderr, "GRAD_RAW dumped=%lld dir=%s' + bytes([92]) + b'n", (long long) n_dumped, rdir.c_str());',
    b'    }',
    b'',
    b'    // Debug probe: read back a slice of the logits. CE reporting exactly ln(n_vocab) means the',
)


def main():
    mode = sys.argv[1]
    if mode == 'add':
        edit(P_AD, AD_INC_OLD, AD_INC_NEW, 'add', True)
        edit(P_AD, AD_OLD, AD_NEW, 'add', True)
        edit(P_OPT, OP_OLD, OP_NEW, 'add', False)
    elif mode == 'del':
        edit(P_OPT, OP_OLD, OP_NEW, 'del', False)
        edit(P_AD, AD_OLD, AD_NEW, 'del', True)
        edit(P_AD, AD_INC_OLD, AD_INC_NEW, 'del', True)
    else:
        raise SystemExit('mode must be add|del')


main()
