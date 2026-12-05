# Qwen4-35B-A3B en la V100 (sm_70): diagnóstico de degeneración

> **Fecha**: 4-5 de diciembre de 2026 · **Hardware**: Tesla V100-PCIE-32GB (Volta sm_70, 32 GiB)
> **Modelo**: `Qwen4-35B-A3B` (MoE ~35B/3B activos, Gated DeltaNet + QSA + tabla n-gram PLE de 20B, visión nativa, 1M de contexto)

## Resumen en 30 segundos

- **EL CASO ESTÁ RESUELTO (05-dic tarde)**: el Qwen4-35B-A3B **SÍ corre coherente y completo en
  la V100** con RustingStrata 1.5.2 y el GGUF `Q4_K_M` de **ggml-org** (tabla n-gram integrada):
  10240/10240 expertos residentes, decode **83.9/80.0 tok/s**, prefill 1513/1946. Ver `VEREDICTO.md`.
- El eslabón era el **empaquetado UD** (tabla PLE en shard aparte), no la V100 ni el checkpoint.
- Queda abierta la vía **ninfer-3090 v0.23.0** (03-dic), que ya carga Qwen4 desde metadata GGUF:
  pendiente re-probar el artefacto WarlaxZ Q8_0 sin flags de Flash-Next (ver `comandos-probados.md`).
- Histórico de la degeneración (por si sirve) abajo.

## El experimento de corte (CPU vs V100)

| Motor | Build | Archivo | Resultado |
|---|---|---|---|
| llama.cpp | sin CUDA (`GGML_CUDA=OFF`), kernels f64/f32 | Q8_0 ggml-org | ✅ **Coherente**: «París es la capital de Francia…» |
| llama.cpp | CUDA 12.4, `CMAKE_CUDA_ARCHITECTURES=70` | UD-Q4_K_M + tabla PLE (`--ple`) | ❌ `333333…` (NaN) |
| RustingStrata | master (dic-2026), CPU | UD-Q4_K_M + `--ple` | ❌ `!!!!!!!!…` |
| RustingStrata | 1.5.0/1.5.1/master, GPU V100 | UD-Q4_K_M / UD-Q4_K_XL | ❌ `!` repetido (`finish=length`) |
| NInfer-all / NInfer-3090 + WarlaxZ V100 | CUDA sm_70 | artefactos `.ninfer` + tabla `.ngram` Q8_0 | ❌ gibberish |

**Firma del síntoma**: `!` repetido o `333` repetido = **argmax cae en el token 0 del vocabulario Qwen** → logits NaN, típico de desbordamiento fp16/bf16 al emular en Volta. Un checkpoint mal convertido da texto incoherente *variado*, no un token fijo.

## Lista de verificación PLE (per-layer n-gram embedding table)

El Qwen4-35B-A3B usa una **tabla n-gram por capa** (`per_layer_token_embd.weight`) que en los GGUF de Unsloth (UD) va **sola en el último shard** (~14,3 GiB). Si no se carga, el modelo genera ruido SIN error aparente.

1. **Pasa el shard `-00001-of-0000N`**, no un fichero suelto.
2. **Indica la tabla explícitamente**: `--ple /ruta/al/ultimo-shard.gguf` (las versiones nuevas) o `--ngram-volume` (NInfer).
3. **Que no haya dos GGUF con PLE en la misma carpeta** (si los hay, el motor elige mal o aborta).
4. **Tabla y modelo de la misma cuantización y de la misma descarga**, sin archivos truncados (comparar bytes con Hugging Face).
5. En RustingStrata, el fix de `--ple` standalone (PR #189/#201, commits de dic-2026) **no está en la 1.5.1**: hay que compilar `main`. El shard-2 del UD es solo la tabla (14,3 GiB, debe quedar en RAM).

## Soporte de arquitectura en llama.cpp

Antes de buscar el problema en el modelo, **verifica que el binario soporte de verdad la arquitectura**:

- El build pre-release `llamacpp-cuda-11671` **carga el GGUF pero falla**: `unknown pre-tokenizer type: 'qwen4'` — sin el pre-tokenizer no genera nada (o generaría ruido sin avisar).
- El build correcto requiere el código con `qwen4exp` en `src/llama-arch.cpp` (+ pre-tokenizer `qwen4`). Verificar con `strings libllama.so | grep qwen4` → debe aparecer `llama_model_qwen4exp` y `llm_graph_input_qwen4exp_ple`.

## Limitaciones de VRAM (32 GB)

- `Q8_0` completo (ggml-org, 49 GB en 3 shards) **no cabe entero** en la V100: `cudaMalloc failed: out of memory` con `-ngl 99`.
- El `UD-Q4_K_M` (22,7 GB) + tabla PLE (14,3 GiB en RAM/VRAM) roza el límite: `-ngl 99` falla por buffer; `-ngl 8` carga pero degenera (ver tabla).
- La tabla n-gram debe residir en RAM (README de RustingStrata: «the second shard holds the 14.3 GiB n-gram table, which stays in RAM»).

## Cómo reproducir

### Prueba CPU coherente (llama.cpp sin CUDA)
```bash
# build GGML_CUDA=OFF
cmake -B build -DGGML_CUDA=OFF && cmake --build build --target llama-cli
./build/bin/llama-cli -m Q4_Q8_0.gguf -ngl 0 -n 80 --temp 0 -p "capital de Francia:"
```

### Prueba V100 degenerada (llama.cpp CUDA sm_70)
```bash
cmake -B build-cuda12 -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build build-cuda12 --target llama-cli
cd /ruta/al/UD-Q4_K_M/
../../build-cuda12/bin/llama-cli \
  -m Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --ple Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf \
  -ngl 8 -n 80 --temp 0 -p "capital de Francia:"
# → 333333333333...
```

### RustingStrata master (con fix --ple)
```bash
git clone https://github.com/RustingStudio/RustingStrata.git
cargo build --release
cd /ruta/al/UD-Q4_K_M/
../target/release/rustingstrata generate \
  --prompt "capital de Francia:" \
  --model Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --ple Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf \
  -n 60 --temp 0
# → !!!!!!!!!!!! (CPU), o `!` también con --gpu
```

### NInfer-3090 (ashalliants) + artefacto WarlaxZ V100
```bash
# compilar master (el release 0.23.0 no tiene los commits Qwen4 del 04-dic, PR #723)
./scripts/v100_build.sh ninfer ninfer-serve   # o cmake genérico
ninfer-serve qwen4_35b_a3b_q8_0_vision.ninfer \
  --host 0.0.0.0 --port 8090 --kv-dtype int8 \
  --ngram-volume qwen4_35b_a3b_q8_0.ngram --vision
curl -s localhost:8090/v1/chat/completions -d '{"model":"Qwen4-35B-A3B",...}'
# → gibberish; el log mostraba: n-gram rows 448 (0 from RAM, 0% of blocks held, 424 block reads)
```

## Artefactos probados y estado

| Artefacto | Fuente | Tamaño | Estado |
|---|---|---|---|
| UD-Q4_K_M (2 shards) | unsloth/Qwen4-35B-A3B-GGUF | 33 GB | degenera en V100 y RS CPU |
| UD-Q4_K_XL (2 shards) | unsloth (el del PR #190 de RS) | 36 GB | degenera en RS (V100 y CPU) |
| Q8_0 (3 shards) | ggml-org/Qwen4-35B-A3B-GGUF | 49 GB | ✅ **coherente en CPU puro**; pendiente test V100 con offload |
| qwen4_35b_a3b_q8_0_vision.ninfer + .ngram | WarlaxZ/Qwen4-35B-A3B-NInfer-V100 | 32 + 22 GB | gibberish en V100 (tabla fuera de RAM) |
| WaveCut / neroued `.ninfer` | 3rd party | 10-34 GB | tokenizer corrupto / incompatible |

## Conclusión provisional

1. **El modelo no está roto**: 49 GB de Q8_0 generan texto perfecto en CPU.
2. **La V100 (sm_70) es el sospechoso principal**: la misma arquitectura se emula mal en Volta (bf16/fp16 → NaN → token 0 = `!` o `333`).
3. Caso **no cerrado**: falta el experimento del Q8_0 con offload parcial en la V100 (en curso) para separar «V100 siempre» de «V100 + quant baja».
4. Esperar a que Qwen/Unsloth/llama.cpp/RS publiquen soporte bf16 correcto en Volta, o probar en una GPU Ampere+ (incluso alquilada una hora).

## Estado de fuentes (dic-2026)

- RustingStrata: commits `2df232d` (PR #189, `--ple` shard en otra carpeta) y `dcc5471` (PR #201, standalone). PRs abiertos: #166 (prefill), #192 (dflash2/qwen4exp), #147 (bug «garbled characters», 29-nov).
- llama.cpp: soporte `qwen4exp` día-0 en master.
- NInfer-3090: soporte Qwen4 solo en master (commits del 04-dic, PR #723); release v0.23.0 es del 03-dic y no lo trae.
