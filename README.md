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

Python 3.12, numpy 2.4, matplotlib 3.10. Llenar aquí las del LLM:
modelo (archivo y hash), commit de llama.cpp.
