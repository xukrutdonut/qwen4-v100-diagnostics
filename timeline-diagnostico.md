# Línea temporal del diagnóstico (04-05 dic 2026)

Cómo se llegó desde «el modelo está roto» hasta «el modelo NO está roto, la V100 es el
eslabón» — con los giros metodológicos que lo enseñan.

## Fase 1 — euforia y caída (04-dic, tarde)

1. **Qwen4-35B-A3B publicado** (04-dic). GGUF disponibles el mismo día en `ggml-org`
   (Q4_K_M, Q2_K, Q8_0, MTP, mmproj) y `unsloth` (UD-Q4_K_M, UD-Q4_K_XL).
2. Descarga del UD-Q4_K_M (33 GB, aria2; `hf download` se atascaba a 0 B/s).
3. Carga en RustingStrata 1.5.0: plan perfecto (100% expertos residentes, 72-80 tok/s
   decode, 2013 tok/s prefill)… **pero la salida es «!» repetido, `finish=length`.**
4. Se probó todo: `--think false`, `chat` directo, la GUI pi… siempre `!`.

## Fase 2 — caza del motor equivocado

5. **Hipótesis A: los GGUFs de Unsloth están mal.** Se probó el UD-Q4_K_XL (el del PR #190
   de RS) → también `!`. Se descargó el Q8_0 de ggml-org (49 GB).
6. **Hipótesis B: RS está roto.** Se instaló RS 1.5.1 oficial → igual. Se compiló master
   con los PRs #192/#193/#194 → igual.
7. **Hipótesis C: NInfer.** Se probaron artefactos de 3 autores (WaveCut, neroued) → tokenizer
   corrupto / incompatible. Se descargó el artefacto **WarlaxZ/Qwen4-35B-A3B-NInfer-V100**
   (el autor de todos los modelos V100 que SÍ funcionan: 27B, Flash-Next) → cargó perfecto
   (36,8 GiB) y **la salida era gibberish**; el log revelaba que la tabla n-gram estaba
   al 0% residente en RAM.
8. **Conclusión (prematura): «el checkpoint Qwen4 está roto de origen, esperar a Qwen».**

## Fase 3 — el usuario lo cuestiona (05-dic)

9. El usuario señala el **fallo lógico**: *«la V100 es el único eslabón común a los 4
   intentos, no solo el modelo»* — y que `!` repetido = **token 0 = logits NaN**, no un
   checkpoint corrupto (que daría texto variado).
10. **Su insight PLE**: la tabla n-gram (shard-2 de los UD, `per_layer_token_embd.weight`,
    14,3 GiB) debe cargarse aparte (`--ple`); sin ella → ruido en embeddings, sin error.
    El fix de `--ple` standalone es de dic-2026 (PR #189/#201) y **la 1.5.1 NO lo tiene**.

## Fase 4 — controlar la PLE como variable

11. Verificado con GGUFReader: el shard-2 del UD es SOLO la tabla PLE (1 tensor).
12. Compilado RS **main** con los fixes → la tabla se carga sin error (vía `--ple` al
    shard-2 real en otra carpeta)… **y sigue `!`**, también en CPU, con el Q4_K_XL.
13. La tabla PLE quedó descartada como «no cargada» (se carga); el rendimiento sí empeora
    con `--cache-ram` clampeado (la tabla de 14,3 GiB compite con estados parked).

## Fase 5 — el experimento de corte (CPU vs V100)

14. **¿El modelo está roto?** → `llama.cpp` compilado **sin CUDA** (`GGML_CUDA=OFF`,
    kernels f64/f32 de 64 bits) con el **Q8_0**:

    > **«París» es la capital de Francia. Es también su ciudad más poblada y se
    > encuentra a orillas del río Sena…** ✅ COHERENTE

    **El checkpoint está bien.** El eslabón es el backend, no el modelo.
15. **¿Y la V100?** → `llama.cpp` CUDA sm_70, UD-Q4_K_M + `--ple`, `-ngl 8`:

    > `[Start thinking] 333333333333…` ❌ DEGENERADO (NaN)

16. Pista adicional: el build pre-release (11671) **ni carga** (sin pre-tokenizer qwen4).
    Verificar siempre que el binario soporta de verdad la arquitectura.
17. Antes de ese test con el `-ngl 99` el Q8_0 no cabía (49 GB) y con offload se atascaba
    leyendo del disco USB → lecciones de I/O (copiar a NVMe, una descarga a la vez).

## Estado final (05-dic, 08:20)

- ✅ Modelo correcto (referencia coherente en CPU puro).
- ❌ V100 (sm_70) degenera con los GGUFs/artefactos actuales en 4 motores.
- ⏳ **Pendiente**: el Q8_0 (el coherente en CPU) en la V100 con offload parcial — si
  también degenera, la V100 queda confirmada como eslabón; si no, el Q8_0 sería servible.
- 🎯 Para cerrar: probar en una GPU Ampere+ (alquilada 1 h) o esperar fix de bf16 en Volta.

## Errores metodológicos cometidos (para no repetir)

1. **Declarar «el modelo está roto» sin correr el corte CPU.** El modelo es el eslabón
   que NUNCA varió de hardware en todas las pruebas… era justo el punto a aislar.
2. **No verificar primero que el binario soporta la arquitectura** (el build 11671 falla
   en el pre-tokenizer; podría haber generado ruido sin aviso).
3. **Interpretar `!` repetido como «modelo corrupto»** en vez de la firma de NaN que es
   (token 0 + argmax saturado).
4. **No separar tabla PLE**: los GGUFs UD dejan la tabla sola; sin `--ple` correcto
   (fix de dic-2026) el motor usa una tabla ausente/malentendida.
5. Lección de I/O: benchmarkear con el modelo en NVMe, no en el USB ASM246X.
