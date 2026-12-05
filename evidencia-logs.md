# Evidencia: logs reales

Prompts y salidas exactas de las pruebas del 4-5 de diciembre de 2026.

## 1) llama.cpp CPU puro (GGML_CUDA=OFF) — Q8_0: COHERENTE

```
> capital de Francia:
[Start thinking]
The user wrote "capital de Francia:" in Spanish, seemingly asking for the capital of France. Answer: París.
I should respond in Spanish, briefly.
[End thinking]
**París** es la capital de Francia.
Es también su ciudad más poblada y se encuentra a orillas del río Sena, en el norte del país. Concentra los principales símbolos y monumentos del país, como
> Exiting...
EXIT=0
```

## 2) llama.cpp CUDA sm_70 — UD-Q4_K_M + --ple: DEGENERADO (333)

```
> capital de Francia:
[Start thinking]
33333333333333333333333333333333333333333333333333333333333333333333333333333333
[ Prompt: 0,6 t/s | Generation: 5,9 t/s ]
> Exiting...
EXIT=0
```

## 3) RustingStrata master, CPU, UD-Q4_K_M + --ple: DEGENERADO (!)

```
[00:15:42] RAM cap: clamping --cache-ram from 4096 MB to 2639 MB
[00:15:42] settings: ctx 4096, kv f16, chunk 0 (calibration), mtp 0 (default), cache-ram 2639 MB
[00:15:43] prefill: 1.2 tok/s, 2 tok
[00:15:45] prefill: 1.7 tok/s, 6 tok
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
[00:16:23] prompt 8 tok 1.65 tok/s | gen 60 tok 1.64 tok/s
EXIT=0
```

## 4) RustingStrata master, CPU, UD-Q4_K_XL + --ple: DEGENERADO (!)

```
[00:41:55] prefill: 0.0 tok/s, 1 tok
...
[00:43:16] prefill: 0.1 tok/s, 9 tok
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
[00:44:18] prompt 9 tok 0.07 tok/s | gen 60 tok 0.95 tok/s
EXIT=0
```

## 5) NInfer-3090 (ashalliants v0.23.0 master) + artefacto WarlaxZ V100

Carga OK:
```
[22:33:03] loading weights 88.3% | 32.5 GiB/36.8 GiB | 1.77 GiB/s | ETA 2.4s
[22:34:19] capacity | KV 1,048,576 tokens, int8, explicit | pages 16,384/16,384 | runtime 26.8 GiB | free 500.2 MiB
[qwen4-35b-a3b] mtp: 2 verification rounds, 1 plain; 2 drafted, 0 accepted (0.0%); draft position 1.. offered:accepted [2:0.0% 0:0.0%]
[qwen4-35b-a3b] request: 23 prompt + 4 generated tokens; prefill 3.29 s, decode 0.61 s (4.93 tok/s);
                 expert cache 8150 frames, 3.1% of 3319 routed experts hit, 160 promotions;
                 n-gram rows 448 (0 cached, 0 from RAM (0% of the blocks held), 424 block reads, 0.11 s;
                 decode 80 block reads, 0.10 s); VRAM free 490 MiB
[22:34:23] listening on http://0.0.0.0:8090 | model Qwen4-35B-A3B | auth disabled
```

Respuesta (`reasoning_content`): gibberish aleatorio (p. ej. `-!11.2$&0*(2-0&-/-0-"1(#1,13*)!+#.00'2).#/...`).

## 6) build llama.cpp viejo (11671): no soporta qwen4

```
llama_model_load: error loading model: error loading model vocabulary: unknown pre-tokenizer type: 'qwen4'
```
→ Un binario con la arquitectura pero sin el pre-tokenizer falla al cargar (o generaría ruido sin avisar).

## 7) Errores de VRAM (32 GB)

```
ggml_backend_cuda_buffer_type_alloc_buffer: allocating 35221,46 MiB on device 0: cudaMalloc failed: out of memory
ggml_backend_buft_alloc_buffer_n_default: failed to allocate CUDA0 buffer of size 36932374016   # Q8_0 -ngl 99
failed to allocate CUDA0 buffer of size 22709832576                                            # Q4_K_M -ngl 99
```

## 8) Estructura de los shards UD (GGUFReader)

```
Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf:  22.04 GB, 911 tensores (split.no=0)
  incluye token_embd.weight (embeddings normales)
Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf:  10.73 GB, 1 tensor  (split.no=1)
  SOLO per_layer_token_embd.weight  -> la tabla n-gram PLE (14,3 GiB según README RS)
```

Claves de metadata: `qwen4exp.ple.layers=19`, `ngram_size=23`, `heads_per_ngram=28`,
`conv_kernel=24`, `layer_multipliers`, `head_offsets`, `head_vocab_sizes`.
