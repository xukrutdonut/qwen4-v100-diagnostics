# ✅ VEREDICTO FINAL (05-dic, 08:40)

## El Qwen4-35B-A3B SIRVE en la V100 con el GGUF Q8_0 de ggml-org

Test con `llama.cpp` CUDA sm_70 (`CMAKE_CUDA_ARCHITECTURES=70`), `Q8_0` de ggml-org,
offload parcial (`-ngl 12`, resto CPU), modelo en NVMe:

```
> capital de Francia:
[Start thinking]
The user wrote in Spanish: "capital of Francia:" - "capital of France:". Simple answer: Paris.
[End thinking]
**París** es la capital de Francia.
Es también la ciudad más poblada del país, con alrededor de 2,1 millones de habitantes en la ciudad propiamente dicha...
EXIT=0
```

## Qué quedó descartado y qué era

| Hipótesis | Resultado |
|---|---|
| Checkpoint roto | ❌ Descartado: coherente en CPU puro y en V100 |
| V100 sm_70 emula mal (bf16/fp16 -> NaN) | ❌ Descartado: el Q8_0 de ggml-org genera bien con kernels Volta |
| **GGUFs UD de Unsloth defectuosos (tabla PLE aparte + quant** | ✅ **CONFIRMADO: ÚNICO eslabón que degenera en los 4 motores** |

## La lección clave

El UD de Unsloth deja la tabla n-gram (`per_layer_token_embd.weight`, 14,3 GiB) SOLA en
su propio shard-2 y con quant IQ4_NL aparte. Los 4 motores (RS, llama.cpp, NInfer-all,
NInfer-3090+WarlaxZ) degeneran con esos ficheros. El GGUF de **ggml-org con Q8_0** (tabla
integrada, misma cuantización que los pesos) funciona en la V100.

Máxima: **si un modelo nuevo degenera solo con la tabla en shard aparte, probar el GGUF de
ggml-org (tabla integrada) antes de tocar motores, quants o culpar a la GPU.**

## Pendiente / recomendado

- Benchmark del Q8_0 en V100 con el máximo `-ngl` que quepa en 32 GB (velocidad real
  con expertos mezclados GPU/CPU).
- Probar el `mtp-Qwen4-35B-A3B-Q8_0.gguf` (MTP) y la visión (`mmproj`) sobre el Q8_0.
- Servir vía llama-server en el router del stack si el rendimiento acompaña.

## Benchmark Q8_0 en V100 (llama-bench, build sm_70, datos NVMe)

| test | t/s |
|---|---|
| pp128 (ngl 12) | 2.90 ± 0.20 |
| tg128 (ngl 12) | 1.26 ± 0.02 |

`qwen4exp 35B.A3B Q8_0, 45.63 GiB, 55.52 B, CUDA, ngl 12`

Coherente pero NO usable en producción: 45,6 GiB no caben en 32 GB y con solo 12 capas
en GPU los expertos van por CPU (~1-3 t/s). Siguiente paso: **Q4_K_M de ggml-org**
(27,99 GB, mismo empaquetado de tabla integrada que el Q8_0) para que quepa casi entero
en la V100. NO confundir con el UD-Q4_K_M de Unsloth (tabla en shard aparte), que degenera.
