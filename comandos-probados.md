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

## NInfer-3090 (ashalliants) 0.23.0 + WarlaxZ V100

```bash
# 1) Compilar master (release v0.23.0 NO trae Qwen4; son commits del 04-dic)
docker run --name ninfer-build -v /mnt/data/modelos/ninfer-3090-src:/src \
  nvidia/cuda:12.8.1-devel-ubuntu24.04 bash -c \
  'apt-get update -qq && apt-get install -y -qq cmake ninja-build g++ ccache pkg-config \
     libzstd-dev libcurl4-openssl-dev libavformat-dev libavcodec-dev libavutil-dev libswscale-dev \
   && cd /src && ./scripts/v100_build.sh ninfer ninfer-serve'

# 2) Servir (memlock=-1 obligatorio: 33 GiB de expertos a pintear en RAM)
docker run --name ninfer-qwen4 --gpus all --network host --ulimit memlock=-1:-1 \
  -v <build>/apps:/app -v /mnt/data/modelos/ninfer/warlaxz-qwen4:/models \
  -e LD_LIBRARY_PATH=/app:/usr/local/cuda/lib64 \
  nvidia/cuda:12.8.1-devel-ubuntu24.04 bash -c \
  'apt-get update -qq && apt-get install -y -qq libavformat60 libavcodec60 libavutil58 \
     libswscale7 libcurl4 libzstd1 \
   && exec /app/ninfer-serve /models/qwen4_35b_a3b_q8_0_vision.ninfer \
      --host 0.0.0.0 --port 8090 --max-context 1048576 --kv-dtype int8 \
      --spec mtp --draft-tokens 2 --vision \
      --ngram-volume /models/qwen4_35b_a3b_q8_0.ngram --reasoning-loop conclude'

curl -s localhost:8090/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B","max_tokens":100,"messages":[{"role":"user","content":"hola"}]}'
```

- Cargó OK (weights 36,8 GiB a ~2,9 GiB/s) pero la salida es gibberish; el log decía:
  `n-gram rows 448 (0 cached, 0 from RAM (0% of the blocks held), 424 block reads)` —
  la tabla n-gram no estaba residente en RAM.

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
