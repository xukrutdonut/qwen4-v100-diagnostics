# Comandos exactos probados (04-05 dic 2026)

Todos ejecutados en Khazad-dum (Tesla V100-PCIE-32GB, OCuLink, host Linux 7.3.1).

## Descarga GGUFs (siempre con aria2c; `hf download` se queda a 0 B/s)

```bash
mkdir -p /mnt/data/modelos/gguf/qwen4-35b-a3b-ud && cd /tmp
cat > qwen4qm.txt <<'EOF'
https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
  out=Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf
  out=Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf
EOF
aria2c -x16 -s16 -c -k1M --max-tries=5 --retry-wait=3 --console-log-level=warn \
  --dir=/mnt/data/modelos/gguf/qwen4-35b-a3b-ud -i qwen4qm.txt
```

> 📌 El shard-2 del UD es SOLO la tabla n-gram (1 tensor: `per_layer_token_embd.weight`, 14,3 GiB).
> Verificado con GGUFReader: shard-1 = 911 tensores; shard-2 = 1 tensor.

## Verificación de integridad (byte a byte vs el tree de HF)

```bash
curl -s "https://huggingface.co/api/models/WarlaxZ/Qwen4-35B-A3B-NInfer-V100/tree/main" | \
  python3 -c "import json,sys; [print(f['size'], f['path']) for f in json.load(sys.stdin) if f['type']=='file' and f['size']>1e6]"
stat -c "%s %n" fichero.gguf   # debe coincidir exacto
head -c 24 modelo.ninfer | xxd # cabecera: 'NINFER' + version
```

## llmama.cpp en CPU puro (kernels f64/f32) — CORRECTO

```bash
cmake -B build -DGGML_CUDA=OFF && cmake --build build --target llama-cli -j
cd /mnt/data/modelos/gguf/qwen4-q8
../build/bin/llama-cli -m Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf \
  -ngl 0 -n 80 --temp 0 -p "capital de Francia:"
```

Salida (referencia coherente):
```
[Start thinking]
The user wrote "capital de Francia:" in Spanish, seemingly asking for the capital of France. Answer: París.
[End thinking]
**París** es la capital de Francia.
Es también su ciudad más poblada y se encuentra a orillas del río Sena...
```

## llama.cpp CUDA sm_70 — DEGENERADO

```bash
cmake -B build-cuda12 -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build build-cuda12 --target llama-cli llama-server -j
cd /home/arkantu/modelos-local/qwen4-35b-a3b-ud   # copia en NVMe para no leer del USB
../../mnt/data/modelos/llama.cpp-src/build-cuda12/bin/llama-cli \
  -m Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --ple Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf \
  -ngl 8 -n 80 --temp 0 -p "capital de Francia:"
```

Salida: `[Start thinking] 333333333333...`

## RustingStrata master (arreglo --ple, solo en main)

```bash
cd /mnt/data/modelos/rustingstrata-src
git checkout main && cargo build --release
cd /mnt/data/modelos/gguf/qwen4-clean   # shard-1 SOLO + tabla aparte
../rustingstrata-src/target/release/rustingstrata generate \
  --prompt "¿Cuál es la capital de Francia?" \
  --model Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --ple Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf \
  -n 60 --temp 0
```

- En CPU y con `--gpu` → `!!!!!!!!...` (`--cache-ram` se clampa ~2,6 GB; la tabla
  de 14,3 GiB no cabe en el buffer de estados *parked*, se lee del disco).

## NInfer-3090 (ashalliants) 0.23.0 + WarlaxZ V100 — RE-PRUEBA en curso

> **Actualización 05-dic tarde**: con el motor **0.23.0** (03-dic) ya NO hace falta compilar master:
> el release ahora carga Qwen4-27B y Qwen4-35B-A3B (`qwen4exp`) desde metadata GGUF (PR #707).
> El binario V100 0.23.0 está extraído en
> `/mnt/data/modelos/ninfer/ashalliants/ninfer-v100-linux-x64-0.23.0-rtx3090/`
> (`ninfer-serve`, `ninfer_bench`, `run-v100.sh`, sm_70; verificado: checksums OK).
> El artefacto WarlaxZ Q8_0 se re-descarga (falló por permisos del dir root-owned; se va a
> `warlaxz-qwen4-dl/` y luego se mueve). El **fallo del 04-dic fue por flags de Flash-Next**
> (`--ngram-volume`, `--mtp-joint-acceptance`, `--cpu-verify-misses`, `--mtp-staged-drafts`,
> `--gdn-async-commit`, `--reasoning-loop`): el motor responde *"this model does not use ... those
> options are for Qwen3.8-Flash-Next only. Remove them"* y hace FATAL. Nueva línea:

```bash
# Servir el Qwen4-35B-A3B Q8_0 con 0.23.0 — SIN flags de Flash-Next, con tabla n-gram residente
docker run --name ninfer-qwen4 --gpus all --network host --ulimit memlock=-1:-1 \
  -v /mnt/data/modelos/ninfer/ashalliants/ninfer-v100-linux-x64-0.23.0-rtx3090:/opt/ninfer \
  -v /mnt/data/modelos/ninfer/warlaxz-qwen4-dl:/models \
  -e LD_LIBRARY_PATH=/opt/ninfer:/usr/local/cuda/lib64 \
  nvidia/cuda:12.8.1-devel-ubuntu24.04 bash -c \
  'apt-get update -qq && apt-get install -y -qq libavformat60 libavcodec60 libavutil58 \
     libswscale7 libcurl4 libzstd1 \
   && exec /opt/ninfer/ninfer-serve /models/qwen4_35b_a3b_q8_0_vision.ninfer \
      --host 0.0.0.0 --port 8090 --kv-dtype int8 \
      --ngram-volume /models/qwen4_35b_a3b_q8_0.ngram'   # NINFER_NGRAM_VOLUME vía flag o env

curl -s localhost:8090/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B","max_tokens":100,"messages":[{"role":"user","content":"capital de Francia?"}]}'
```

- Puntos a vigilar: la tabla n-gram debe quedar **residente en RAM** (en el intento anterior
  `n-gram rows 448 (0 cached, 0 from RAM (0% of the blocks held))` → gibberish); darle memoria
  para la tabla (21,8 GiB Q8_0) + los pesos (36,8 GiB).
- Si carga coherente → `ninfer_bench` para medir y completar la columna comparativa Qwen4 en NInfer.

## Bench obtenidos (por si sirven de referencia)

| Motor | Config | Prefill | Decode |
|---|---|---|---|
| RS 1.5.x | Q4_K_M, 100% expertos residentes, V100 | 2013 tok/s | 72-80 tok/s |
| RS 1.5.x | warm-up 512 tok | 512/0.3 s | – |
| llama.cpp V100 | UD-Q4_K_M `-ngl 8` degenerado | 0,6 t/s (mix CPU) | 5,9 t/s |
| llama.cpp CPU | Q8_0 (coherente) | lento (f64) | lento |

## Lecciones de I/O

- `/mnt/data` es un **disco USB (ASM246X)**. Leer el modelo y descargar a la vez → el
  loader muere de SIGKILL 137 (sin OOM en dmesg) o se atasca 20 min. **Copiar el GGUF a
  `/home/arkantu/modelos-local` (NVMe) antes de probar**.
- aria2c con resume quedándose «reconciliando» sin avanzar el bitfield final → matar y
  `curl -C -` (un stream) termina.
- Dos robustas por la noche = probablemente carga de I/O extrema (2 contenedores con
  `--gpus all` + descargas masivas); dejar un solo consumidor de GPU.
