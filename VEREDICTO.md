# ✅ VEREDICTO ACTUALIZADO (05-dic, tarde — tras RS 1.5.2 y ninfer 0.23.0)

## El Qwen4-35B-A3B SIRVE en la V100: RS 1.5.2 con el GGUF Q4_K_M de ggml-org

Estado real de hoy (cambia el diagnóstico previo que aún decía "degenera en 4 motores"):

| Config | Resultado |
|---|---|
| **RustingStrata 1.5.2, GGUF `qwen4-35b-a3b-q4km-ggml` (ggml-org, 3 shards)** | ✅ **CORRENTE y COMPLETO**: 10240/10240 expertos residentes, hit 100%, decode **83.9/80.0 tok/s**, prefill 1513/1946. Bench: `rustingstrata-benchmarks/qwen4-35b-q4km-ggml-v152.json`. |
| llama.cpp sin CUDA (f64/f32), Q8_0 ggml-org | ✅ Coherente (referencia CPU) |
| llama.cpp CUDA sm_70, UD-Q4_K_M + `--ple` | ❌ `333…` (NaN) |
| RustingStrata ≤1.5.1, packs UD (tabla PLE en shard aparte) | ❌ `!` repetido |

## Qué resolvió el caso

- **El eslabón era la tabla n-gram / el empaquetado UD** (tabla `per_layer_token_embd.weight`
  de 14,3 GiB en shard aparte), NO la V100 ni el checkpoint. El GGUF de **ggml-org con la tabla
  integrada** (Q8_0 y Q4_K_M) corre bien en Volta.
- **RS 1.5.2** (release 05-dic) carga el Q4_K_M de ggml-org sin `--ple` (tabla integrada) y el
  Qwen4 queda a full residency en los 32 GB → workhorse fiable (razonamiento, tool-call, JSON, ES).
- Verificado hoy con bench: decode 83.9/80.0, prefill 1513/1946 — **sin cambios vs 1.5.1**,
  dentro del ruido.

## Qué queda abierto (vía ninfer 0.23.0)

- **Ashalliants/ninfer-3090 v0.23.0 (03-dic) ya carga Qwen4-27B y Qwen4-35B-A3B** (`qwen4exp`)
  desde metadata GGUF (PR #707), validado en la V100 con checkpoints sintéticos (top-1 12/12 y
  11/12 vs FP64, MTP bit-exact). **Antes "refusaba" los packs Qwen4**; ahora los lee.
- El fallo del 04-dic con `warlaxz-qwen4` fue por **flags de Flash-Next** (`--ngram-volume`,
  `--mtp-*`, `--cpu-verify-misses`, `--gdn-async-commit`) = "solo para Qwen3.8-Flash-Next" → FATAL
  al arrancar; **NO fue rechazo del archivo**. Con el motor 0.23.0 y flags correctos es viable.
- Artefacto WarlaxZ/Qwen4-35B-A3B-NInfer-V100 (Q8_0): se está re-descargando para re-probar con
  el motor 0.23.0 sin flags de Flash-Next y con la tabla n-gram residente (en el intento anterior
  estaba al 0% en RAM → gibberish). Ver `comandos-probados.md` (sección NInfer) para el comando
  corregido. **Pendiente de confirmar coherencia + velocidad.**

## La lección clave (se mantiene)

Si un Qwen4 nuevo degenera, **probar el GGUF de ggml-org (tabla integrada) antes de tocar
motores/quants/culpar a la GPU**; y si un motor rechaza un flag, comprobar que esos flags
corresponden a la arquitectura correcta (Qwen4 ≠ Flash-Next).

## Pendiente

- [ ] Re-probar WarlaxZ Q8_0 con ninfer 0.23.0 (sin flags Flash-Next, tabla n-gram en RAM).
- [ ] Si coherente: bench Qwen4 en NInfer vs RS (la columna comparativa que faltaba).
- [ ] (Optativo) looped Qwen4-3x-q4 (Shokou1) — parche runtime llama.cpp, no RS; otra tarea.