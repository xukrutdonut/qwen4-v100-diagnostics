# Config de despliegue en producción — `rs-serve` (08-dic-2026)

> **Estado vivo** capturado de `docker inspect rs-serve` el 08-dic-2026.
> La fuente de verdad del CMD es el **contenedor**, no un fichero (rs-update.sh
> usa `docker start`, que reutiliza el CMD existente). Si se pierde el contenedor,
> esta es la config para reconstruirlo.

## Contenedor

| Campo | Valor |
|---|---|
| Nombre | `rs-serve` |
| Imagen | `nvidia/cuda:12.8.1-devel-ubuntu24.04` |
| Network | `host` |
| Restart | `unless-stopped` |
| GPU | `--gpus all` (capa [`gpu`], device `-1`) |
| Env | `LD_LIBRARY_PATH=/usr/local/cuda/lib64` |

## Binds

| Host | Contenedor |
|---|---|
| `/home/arkantu/rustingstrata` | `/rs` (binario vivo) |
| `/home/arkantu/modelos-local` | `/models` (GGUF en NVMe) |
| `/mnt/data` | `/mnt/data` (disco USB) |
| `/home/arkantu/.cache/rusting_strata` | `/root/.cache/rusting_strata` (KV persistente / estado) |

## CMD (serve)

```bash
bash -c 'cd /rs && exec ./rustingstrata serve \
  --models-dir /models \
  --addr 0.0.0.0:8080 \
  --gpu \
  --ctx 262144 \
  --kv f16 \
  --cache-ram 24576 \
  --mtp 2 \
  --allowed-hosts 192.168.0.100 \
  --think false'
```

## `docker run` equivalente (reconstrucción)

```bash
docker run -d --name rs-serve --gpus all --restart unless-stopped --network host \
  -v /home/arkantu/rustingstrata:/rs \
  -v /home/arkantu/modelos-local:/models \
  -v /mnt/data:/mnt/data \
  -v /home/arkantu/.cache/rusting_strata:/root/.cache/rusting_strata \
  -e LD_LIBRARY_PATH=/usr/local/cuda/lib64 \
  nvidia/cuda:12.8.1-devel-ubuntu24.04 bash -c \
  'cd /rs && exec ./rustingstrata serve --models-dir /models --addr 0.0.0.0:8080 \
     --gpu --ctx 262144 --kv f16 --cache-ram 24576 --mtp 2 \
     --allowed-hosts 192.168.0.100 --think false'
```

## Modelo servido

- `Qwen4-35B-A3B-Q4_K_M` (GGUF de **ggml-org**, tabla n-gram integrada — no el empaquetado UD).
- MTP head: `mtp-Qwen4-35B-A3B-Q8_0.gguf` (capa 40, standalone).

## Por qué estos flags (aprendizajes clave)

- **`--kv f16`** (antes `q4`): arregla el loop de repetición en contexto largo
  (>60k tokens, 37 tools → 37.242 tok degenerados, `finish=cut`). El loop NO se
  arregla subiendo la cuantización de pesos (Q4_K_M es el techo de la V100;
  Q8_0 no cabe → offload a 1-3 tok/s). Se arregla subiendo la precisión del KV,
  que es donde se comprimían las activaciones de atención. VRAM: 24.760 → 28.744 MiB.
- **`--cache-ram 24576`** (default 4096): retener ~21 flujos grandes de 60k en
  RAM host (20 KB/token f16) sin re-prefill al alternar entre ellos. Posibilidad
  gracias a tener 53 GB de RAM libre (91 total).
- **`--mtp 2`**: drafting MTP de 2 pasos; los ~101-112 tok/s dependen de él.
  **No combinable con `--parallel`** (el cómputo paralelo lo apaga).
- **`--think false`**: evita que el orquestador (pi/Hermes) fuerce `reasoning_effort`
  que vuelca todo a `reasoning_content` y agota `max_tokens` con `finish=length`.
- **`--ctx 262144`**: ventana por flujo; el total de los contextos concurrentes se
  reparte del pool (la matemática es `Σ tokens ≤ ~220-250k`).

## Medidas de verificación (08-dic)

- Loop de repetición: probe 8 capitales → `finish: stop`, 0 duplicadas.
- VRAM: 28.744 MiB / 32.768 (3.751 libres).
- Latencias 4 simultáneas: `req1 5,3s · req2 6,1s · req3 7,0s · req4 7,9s` (serial ~15,8s).