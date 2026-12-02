# prefix-sched — Equipo 8, TC2038 Midterm 1

Planificación de peticiones a un LLM para reutilizar la caché de prefijos
sin pasarse de un límite de espera. Todo el código es Python y determinista
(semillas fijas).

## Qué hay

| Ruta | Contenido |
| --- | --- |
| `src/trie.py` | Trie comprimido de tokens; DFS iterativo que entra primero por la rama de la caché |
| `src/cost.py` | Tokens recalculados de un orden, tiempo de servicio y costo |
| `src/schedulers.py` | FCFS, LPM, k-LPM, DFS-EDF (ventanas) y DFS-EDF-R (replanifica) |
| `src/simulator.py` | Simulador de eventos: llegadas, cola, TTFT y plazos |
| `src/workload.py` | Prompts sintéticos, llegadas Poisson y por sesiones, carga de SQuAD |
| `src/metrics.py` | EM y F1 de SQuAD y acuerdo entre corridas |
| `src/llm_client.py` | Cliente de llama.cpp server |
| `experiments/` | E1 a E5 y las figuras |
| `results/` | CSV y figuras generadas |
| `tests/` | Pruebas (incluye optimalidad del DFS por fuerza bruta) |

## Reproducir lo que corre sin LLM (E1, E2, E5)

```bash
pip install -r requirements.txt
make test      # 9 pruebas
make sim       # E1, E2, E5 (E5 tarda unos minutos)
make figures
```

## Correr E3 y E4 con el LLM (en la Mac)

1. Compilar llama.cpp (`brew install llama.cpp` o desde el repo) y bajar un
   modelo instruct de 1 a 3B en GGUF, por ejemplo Qwen2.5-1.5B-Instruct Q4_K_M.
   Anotar el nombre exacto del archivo y su hash (`shasum -a 256`).
2. Levantar el servidor con un solo slot:
   `llama-server -m modelo.gguf --parallel 1 --ctx-size 4096 --port 8080`
3. Bajar SQuAD v1.1 dev (`dev-v1.1.json`) del sitio oficial de SQuAD.
4. `make llm SQUAD=ruta/dev-v1.1.json`

Antes de lanzar todo, revisar con una sola llamada que la respuesta de
`/completion` trae `timings.prompt_n` (tokens procesados). Si su versión usa
otros nombres, ajustar `src/llm_client.py`. llama.cpp suele reprocesar al
menos 1 token aunque el prompt completo esté en caché, así que en E3 se
espera hasta 1 token de diferencia por petición entre lo predicho y lo medido.

Con los tiempos de E3 se recalibra `ServiceModel` (tokens por segundo y
costo fijo) y se vuelve a correr E5.

## Versiones usadas en el simulador

Python 3.12, numpy 2.4, matplotlib 3.10 (E6 y E7: Python 3.13, NumPy 2.5).

## Versiones usadas en E3 y E4 (LLM)

- Modelo: `qwen2.5-1.5b-instruct-q4_k_m.gguf` (Qwen/Qwen2.5-1.5B-Instruct-GGUF),
  SHA-256 `6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e`.
- llama.cpp b12774, commit `171527522610996f5f0acf12334e185156ca8f44` (Homebrew).
- Servidor: `llama-server -m qwen2.5-1.5b-instruct-q4_k_m.gguf --parallel 1 --ctx-size 4096 --cache-ram 0 --port 8080`.
- **`--cache-ram 0` es obligatorio** en versiones recientes de llama.cpp: por defecto el
  servidor guarda prompts anteriores en RAM (8 GB) y los restaura aunque ya no estén
  en el slot. Con eso la caché deja de ser "solo el último prompt", el prompt de
  limpieza no la vacía y E3 mide muchos menos tokens que el modelo (con la opción
  por defecto: 20,688 medidos contra 38,379 predichos en orden de llegada).

## E6, E7 y el póster

```bash
python -m experiments.e6_costo_planificador   # costo por decisión vs. P y L; cola real en E5
python -m experiments.e7_clasico_escala       # EDF clásico, escalabilidad en n y determinismo
python experiments/poster_figures.py results <carpeta_del_poster>
python experiments/poster_tables.py <carpeta_del_poster>   # después de make llm
```
