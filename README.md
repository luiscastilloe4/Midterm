# prefix-sched: reutilización de prefijos con límite de espera para peticiones a un LLM

**Equipo 8** · TC2038 Análisis y Diseño de Algoritmos Avanzados, grupo 603 · Tecnológico de Monterrey, Campus Monterrey · Otoño 2026
Luis Enrique Castillo · Carlos Emiliano Nava Flores · Desiderio Iván Ortegón Mortón · Fernando Robles Vidrio

Planificador en línea que decide en qué orden atender peticiones a un LLM para recalcular menos tokens de prompt sin pasarse del tiempo de espera que tolera cada usuario. La contribución es **DFS-EDF-R**: primero filtra las peticiones que todavía pueden llegar a tiempo y, entre ellas, elige la que comparte el prefijo más largo con la caché. Todo el código es Python y determinista (semillas fijas).

## Problema y motivación

El caso de uso es un asistente que responde preguntas sobre documentos. Cada prompt es instrucción + documento + pregunta, y el costo lo domina el *prefill*. El servidor guarda en su caché KV solo el último prompt `c`, así que al atender `p` recalcula `cost(p | c) = |p| − LCP(c, p)` tokens. Otra pregunta sobre el mismo documento recalcula 20 tokens (0.03 s), y una sobre un documento nuevo, 1,320 (0.68 s). Por eso el orden de servicio decide cuánto trabajo se repite.

A la vez, cada usuario tolera una espera máxima `W` hasta el primer token (TTFT = espera + prefill). Si solo se maximiza la reutilización, las peticiones que no comparten nada con las demás llegan tarde. En batch el problema está resuelto (el DFS del trie de prompts es óptimo, SGLang), pero en línea y con límites de TTFT decidir si se pueden cumplir todos es NP-difícil (Dexter et al., 2025).

**Temas del curso que integra:** planificación greedy con plazos (EDF y su argumento de intercambio, Kleinberg y Tardos §4.2) e indexación con árboles recorridos en DFS (trie comprimido), aplicados a la asignación de un recurso escaso (el prefill de un servidor).

## Pregunta de investigación e hipótesis

> ¿Puede un planificador en línea atender a tiempo más peticiones que LPM (greedy de prefijo más largo), recalcular al menos 30% menos tokens que el orden de llegada (FCFS) y no cambiar la calidad de las respuestas?

- **H1.** Filtrar por factibilidad antes de maximizar la reutilización sube el porcentaje de peticiones a tiempo.
- **H2.** La reutilización baja los tokens recalculados y con eso sube la capacidad del servidor.
- **H3.** La calidad y la consistencia no dependen del orden, porque ningún prompt cambia.

## Del Midterm 1 al Midterm 2 (hitos M1–M4)

| Hito | Qué se hizo | Dónde está |
| --- | --- | --- |
| **M1. Algoritmo central** | Trie comprimido de tokens; su DFS da el orden óptimo en batch y el mínimo exacto de tokens. Modelo de costo con LCP. | `src/trie.py`, `src/cost.py`, `tests/test_trie.py`, E1, E2 |
| **M2. Evaluación controlada** | Simulador de eventos discretos (un servidor, caché de un prompt, TTFT y plazos) y políticas FCFS, LPM, k-LPM y DFS-EDF por ventanas. | `src/simulator.py`, `src/schedulers.py`, E5 |
| **M3. Preservación de calidad y asignación de recursos** | DFS-EDF-R (filtro de factibilidad + Lema 1). Objetivo, restricciones y umbrales fijados antes de los benchmarks finales. Validación del modelo de tokens y medición de calidad y consistencia con un LLM real. | `DFSEDFReplan` en `src/schedulers.py`, E3, E4, `tests/test_dfs_edf_r.py` |
| **M4. Benchmark y sistema final** | Comparación contra la línea base sin optimizar (FCFS), el algoritmo clásico del curso (EDF) y LPM / k-LPM; workloads de 500 a 10,000 peticiones; 3 semillas; costo por decisión; determinismo. | E5, E6, E7 |

**Cambios tras la retroalimentación del Midterm 1** (defender el proyecto con un análisis computacional correcto que se vea en los benchmarks):

- El costo se define con el prefijo común más largo (LCP) y el límite se aplica al TTFT (espera + prefill), con un objetivo formal lexicográfico.
- El pseudocódigo deja explícito que las peticiones infactibles se aplazan, no se eliminan, y se dan las condiciones exactas de optimalidad en batch.
- El Lema 1 se corrigió: necesita que ningún prompt pendiente sea prefijo de otro (hay un contraejemplo en las pruebas).
- Se agregaron E6 (costo por decisión y modelo de carga), E7 (EDF clásico, escalabilidad y determinismo), el p99 junto al porcentaje a tiempo, y E3/E4 con llama.cpp.

## Definición formal

- **Entrada:** peticiones `r_i = (p_i, a_i)` con `|p_i| ≤ L` tokens y llegada `a_i`; límite `W` y plazo `d_i = a_i + W` (E7 también prueba `W_i ∈ {2, 5, 10}` s).
- **Modelo:** un servidor no expropiativo; la caché guarda solo el último prompt `c`. `τ(p | c) = c0 + cost(p | c) / v`.
- **TTFT:** `TTFT_i = (s_i − a_i) + τ(p_i | c) ≤ W` para estar a tiempo. **Holgura:** `slack(r) = d_r − t − τ(p_r | c)`; `r` es factible si `slack(r) ≥ 0`.
- **Salida:** un orden de servicio `π` elegido en línea.
- **Objetivo:** maximizar `|{i : TTFT_i ≤ W}|` y, después, minimizar `Σ_k cost(p_π(k) | p_π(k−1))`.
- **Supuestos:** caché de un solo prompt; el orden no cambia ningún prompt; domina el prefill; ningún prompt pendiente es prefijo de otro (solo para el Lema 1).

## Arquitectura

```
flujo de peticiones (p_i, a_i, d_i)
        │
        ▼
planificador (src/schedulers.py)  ── filtro de factibilidad + barrido de LCP
        │
        ├──► simulador de eventos (src/simulator.py): TTFT, plazos, tokens, costo
        └──► llama.cpp, 1 slot, caché KV de prefijos (src/llm_client.py)
                    │
                    ▼
             respuestas vs. referencias de SQuAD (src/metrics.py: EM, F1, acuerdo)
```

| Ruta | Contenido |
| --- | --- |
| `src/trie.py` | Trie comprimido de tokens (aristas como vistas, no copias); DFS iterativo que entra primero por la rama de la caché |
| `src/cost.py` | Tokens recalculados de un orden, modelo de servicio (`v`, `c0`) y costo en USD |
| `src/schedulers.py` | FCFS, LPM, k-LPM, DFS-EDF (ventanas) y **DFS-EDF-R** (nuestra política) |
| `src/simulator.py` | Simulador de eventos: llegadas, cola, TTFT y plazos |
| `src/workload.py` | Prompts sintéticos, llegadas Poisson y por sesiones, carga de SQuAD |
| `src/metrics.py` | EM y F1 de SQuAD y acuerdo entre corridas |
| `src/llm_client.py` | Cliente de llama.cpp server (prompts como ids de token) |
| `experiments/` | E1 a E7, figuras y tablas del póster |
| `results/` | CSV y figuras generadas |
| `tests/` | 20 pruebas de corrección, casos límite y reproducibilidad |

## Algoritmo: DFS-EDF-R

Un envío (empates por orden de llegada):

```
1: F ← {r ∈ P : slack(r) ≥ 0}                         ▷ factibles
2: si F = ∅: devolver argmax_{r ∈ P} LCP(c, p_r)       ▷ se aplazan, no se eliminan
3: U ← {r ∈ F : slack(r) < h}                          ▷ urgentes
4: si U ≠ ∅: devolver argmin_{r ∈ U} d_r               ▷ EDF
5: devolver argmax_{r ∈ F} LCP(c, p_r)                 ▷ Lema 1
```

La versión final usa `h = 0` (entonces `U = ∅`): la urgencia empeora el resultado (ablación de E5).

**Estructuras de datos.** El trie comprimido da el óptimo en batch (su DFS) y el mínimo exacto de tokens como referencia. En línea, la cola es un `dict` en orden de llegada que se recorre con una comparación de LCP sobre arreglos de enteros (`numpy.uint32`).

**Lema 1.** Si los prompts pendientes son libres de prefijos, el primer elemento del DFS del trie que entra primero por la rama de `c` es `argmax_p LCP(c, p)`. *Idea:* el DFS baja por el camino de `c` hasta el subárbol más profundo que contiene peticiones; cualquier otra petición sale del camino más arriba. Por eso un barrido lineal hace la misma elección que el trie sin mantenerlo con inserciones y borrados.

**Invariantes.** I1: mientras alguna petición pueda llegar a tiempo, no se atiende una que no. I2: cada petición se atiende exactamente una vez. I3: mismo input, mismo orden.

**Garantías.** En cada paso, sin urgencia, la elección maximiza el prefijo compartido entre las factibles (no es óptima para los plazos). En batch (todas disponibles, `W = ∞`) se vuelve LPM, que es un orden DFS y alcanza el mínimo de tokens; se comprueba por fuerza bruta en las 6! permutaciones y contra los tokens de las aristas del trie. En línea no hay garantía global (NP-difícil).

## Complejidad

| Operación | Tiempo | Espacio extra |
| --- | --- | --- |
| Un envío | O(P · L) | O(1) |
| Flujo de n peticiones | O(n² L) peor caso | O(1) |
| Construir trie / DFS (batch) | O(T) / O(N) | O(N) |
| Sort lexicográfico (batch) | O(L n log n) | O(T) |

P pendientes, L largo máximo, T = Σ|p_i|, N ≤ T nodos; no se cuentan los prompts ya guardados.

**Medido (E6, mediana de 31 corridas; 11 cuando P > 1,000):** `t = P(α + βL)` con α = 2.1 µs por petición y β = 0.48 ns por token (R² = 0.998). En E5 la cola llega a 77 como máximo, así que decidir toma ≤ 0.13 ms contra ≥ 30 ms del prefill más barato (sobrecosto ≤ 0.011% del prefill). No se paraleliza: un barrido paralelo no bajaría el TTFT.

**Capacidad.** Carga `ρ = λ E[τ]`, con `E[τ] = c0 + E[cost]/v`. A 2 pet/s, FCFS recalcula 1,094 tokens por petición (ρ = 1.13, inestable) y DFS-EDF-R 761 (ρ = 0.80): la capacidad sube de 1.8 a 2.5 pet/s.

## Configuración experimental

| Elemento | Valor |
| --- | --- |
| Workloads del simulador | 500 a 10,000 prompts sintéticos (instrucción 300 tokens, 3 instrucciones + documento 1,000 + pregunta 20; 10 preguntas por documento), llegadas por sesiones o Poisson |
| Workload del LLM | 200 preguntas fijas de SQuAD v1.1 dev con sus respuestas de referencia, elegidas con la semilla 0 (`load_squad`); los tokens se guardan localmente en `results/squad_tokens.json`, que no se sube |
| Métodos | FCFS (línea base sin optimizar), EDF clásico, LPM, 2-LPM y 4-LPM, DFS-EDF por ventanas, DFS-EDF-R; en el LLM: llegada, por documento, sort lexicográfico, DFS del trie |
| Repeticiones | Simulador: semillas 0, 1, 2 (media y min–max). E6: mediana de 31 corridas (11 cuando P > 1,000). E4: 5 corridas por orden |
| Modelo de servicio | Provisional `v = 2,000` tokens/s, `c0 = 0.02` s; calibrado en E3: `v = 3,512`, `c0 = 0.019` |
| Precio | USD 0.10 por millón de tokens de entrada recalculados (parámetro de `PriceModel`) |
| LLM | `qwen2.5-1.5b-instruct-q4_k_m.gguf` (Qwen/Qwen2.5-1.5B-Instruct-GGUF), SHA-256 `6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e` |
| Servidor | llama.cpp b12774, commit `171527522610996f5f0acf12334e185156ca8f44` (Homebrew): `llama-server -m qwen2.5-1.5b-instruct-q4_k_m.gguf --parallel 1 --ctx-size 4096 --cache-ram 0 --port 8080` |
| Muestreo | temperatura 0, semilla 42, máximo 32 tokens de salida, parada en salto de línea, `cache_prompt: true`; la caché se vacía antes de cada orden |
| Software | Python 3.12, numpy 2.4, matplotlib 3.10 (E1, E2, E5); Python 3.13, NumPy 2.5 (E6, E7) |
| Hardware | E3/E4: Mac con Apple Silicon (arm64) y 16 GB de RAM. E6/E7: VM Linux de 2 vCPU. Los tiempos absolutos de E6 dependen de la máquina; la forma lineal no |

**`--cache-ram 0` es obligatorio** en versiones recientes de llama.cpp: por defecto el servidor guarda prompts anteriores en RAM (8 GB) y los restaura aunque ya no estén en el slot. Con eso la caché deja de ser "solo el último prompt" y E3 mide muchos menos tokens que el modelo (con la opción por defecto: 20,688 medidos contra 38,379 predichos en orden de llegada).

## Umbrales de éxito (fijados antes de los benchmarks finales)

| Criterio | Umbral | Resultado |
| --- | --- | --- |
| Tokens recalculados vs. FCFS | ≥ 30% menos | **Cumplido** (−30%) |
| % a tiempo vs. LPM | mayor | **Cumplido** (92.3% vs. 86.5%) |
| Sobrecosto del planificador | < 1% del prefill | **Cumplido** (≤ 0.011%) |
| Decisiones idénticas al repetir | 100% | **Cumplido** (72/72) |
| Modelo de tokens vs. llama.cpp (E3) | ≤ 1 token por petición | **Cumplido** (error máximo 0) |
| Exact Match vs. orden de llegada (E4) | pérdida ≤ 1 punto | **Cumplido** (pérdida 0.0) |
| Acuerdo en 5 corridas (E4) | ≥ orden de llegada | **Cumplido** (100% vs. 100%) |

## Resultados

### Ahorro de recursos (simulador, E5: W = 5 s, media de 3 semillas)

| Política | Sesiones 2 pet/s: tokens (M) | a tiempo | p99 (s) | USD | Poisson 1.75 pet/s: a tiempo | p99 (s) |
| --- | --- | --- | --- | --- | --- | --- |
| FCFS = EDF | 2.19 | 5.5% | 166.5 | 0.219 | 6.8% | 127.9 |
| LPM | 1.42 | 86.5% | 11.7 | 0.142 | 63.1% | 21.1 |
| 4-LPM | 1.48 | 76.7% | 12.2 | 0.148 | 38.6% | 22.4 |
| DFS-EDF (ventanas) | 1.59 | 54.3% | 23.0 | 0.159 | 34.6% | 38.2 |
| **DFS-EDF-R** | **1.52** | **92.3%** | 66.2 | **0.152** | **92.3%** | 300.5 |

- **H1 se cumple:** +5.8 puntos sobre LPM con sesiones, +29.2 con Poisson, 76.3% vs. 58.2% con W = 2 s. Con W_i ∈ {2, 5, 10} s: EDF 5.2%, LPM 80.7%, DFS-EDF-R 85.8%.
- **H2 se cumple:** −30% de tokens contra FCFS; +7% contra LPM, que es el precio de priorizar a quien todavía alcanza.
- **El costo es la cola:** el p99 sube porque las infactibles esperan a que se vacíe la cola (con Poisson a 1.75 pet/s, ρ ≈ 1.0).

### Ahorro de recursos con el LLM real (E3, 200 preguntas)

| Orden | Tokens de prefill | Prefill (s) | Tiempo de pared total (s) | Mediana por petición (ms) |
| --- | --- | --- | --- | --- |
| Llegada (línea base) | 38,379 | 14.57 | 48.5 | 240.6 |
| DFS del trie (= DFS-EDF-R en batch) | 19,335 | 9.33 | 43.2 | 224.2 |

El orden DFS recalcula 49.6% menos tokens, acelera el prefill 1.56× y baja el tiempo de pared de principio a fin 11% (la generación no se acelera). El modelo de tokens coincide exactamente con lo que mide llama.cpp (error máximo 0 por petición).

**Memoria (E2).** Con 10,000 prompts, trie + DFS usa 5.08 MB de pico contra 51.28 MB del sort lexicográfico, aunque tarda más en Python (105.7 ms contra 46.7 ms).

### Calidad y consistencia (E4, 5 corridas por orden)

| Orden | EM | F1 | Acuerdo |
| --- | --- | --- | --- |
| Llegada (línea base) | 32.5 ± 0.0 | 55.14 | 100% |
| Por documento | 32.5 ± 0.0 | 55.14 | 100% |
| Sort lexicográfico | 32.5 ± 0.0 | 55.14 | 100% |
| DFS del trie | 32.5 ± 0.0 | 55.14 | 100% |

**H3 se cumple:** el orden no cambia las respuestas. EM mide exactitud contra las referencias de SQuAD y F1 mide qué tanto de la respuesta de referencia cubre la del modelo.

### Escalabilidad (E7: sesiones, 2 pet/s, W = 5 s, 3 semillas)

| n | FCFS a tiempo | LPM a tiempo | DFS-EDF-R a tiempo | FCFS p50 (s) | DFS-EDF-R tokens/pet. | DFS-EDF-R ms/decisión |
| --- | --- | --- | --- | --- | --- | --- |
| 500 | 14.5% | 86.1% | 92.0% | 22.4 | 780 | 0.018 |
| 1,000 | 9.1% | 84.8% | 90.3% | 60.5 | 776 | 0.024 |
| 2,000 | 5.5% | 86.5% | 92.3% | 87.4 | 761 | 0.021 |
| 5,000 | 2.2% | 82.9% | 90.1% | 256.4 | 762 | 0.032 |
| 10,000 | 0.9% | 86.0% | 91.9% | 300.1 | 766 | 0.026 |

FCFS se degrada con n (ρ > 1); DFS-EDF-R se mantiene estable en porcentaje a tiempo, tokens por petición y tiempo de decisión.

### Determinismo y variabilidad

- **Decisiones del algoritmo:** 72 de 72 corridas repetidas dan el mismo orden y los mismos TTFT (`results/e7_determinismo.csv`), y hay pruebas automáticas de lo mismo.
- **Respuestas del LLM**, medidas aparte: 100% de acuerdo en 5 corridas para cada orden (E4).
- **Fuentes de variación que quedan:** los tiempos de pared de E2, E6 y E3 dependen de la máquina y de la carga del sistema; llama.cpp puede reprocesar al menos 1 token aunque el prompt esté en caché; no se probó si las respuestas cambian entre máquinas distintas.

### Ablaciones (E5)

- **Ventanas de re-planificación:** alargar la ventana Δ de 0 a 2 s baja el porcentaje a tiempo de 55.5% a 50.4%.
- **Urgencia tipo EDF:** subir h de 0 a 2 s baja el porcentaje a tiempo de 92.3% a 78.7%.

## Limitaciones

- La caché es de un solo slot.
- El simulador usa tokens sintéticos.
- Los resultados del simulador usan las constantes de servicio provisionales, no las calibradas en E3.
- Las peticiones infactibles pueden esperar sin límite, y eso hace pesado el p99.
- No se registran los tokens de salida. Están acotados a 32 por petición, y el planificador solo actúa sobre los tokens de entrada.
- El LLM se probó con un solo modelo pequeño (1.5B) y 200 preguntas.

## Trabajo futuro (beneficio → criterio de aceptación)

1. **Rechazar las infactibles al llegar** → p99 ≤ el de LPM con ≥ 92% a tiempo, reportando el % rechazado y los tokens por petición completada.
2. **Caché LRU de k slots** → los tokens no aumentan con k.
3. **Calibrar v y c0 con E3 y adaptar h a la carga** → el mismo ranking con tiempos reales, a 1 punto o menos del mejor h fijo en cada tasa.

## Reproducir

```bash
pip install -r requirements.txt
make test      # 20 pruebas
make sim       # E1, E2, E5 (E5 tarda unos minutos)
make bench     # E6 y E7
make figures
```

**E3 y E4 con el LLM (en la Mac):**

1. Instalar llama.cpp (`brew install llama.cpp`) y bajar `qwen2.5-1.5b-instruct-q4_k_m.gguf`. Verificar el hash con `shasum -a 256`.
2. Levantar el servidor con el comando de la tabla de configuración: un slot y `--cache-ram 0`.
3. Bajar SQuAD v1.1 dev (`dev-v1.1.json`) del sitio oficial.
4. `make llm SQUAD=ruta/dev-v1.1.json`

Antes de lanzar todo, revisar con una sola llamada que `/completion` devuelva `timings.prompt_n`. Si la versión de llama.cpp usa otros nombres, ajustar `src/llm_client.py`.

**Póster:**

```bash
python experiments/poster_figures.py results <carpeta_del_poster>
python experiments/poster_tables.py <carpeta_del_poster>   # después de make llm
```

## Pruebas

| Archivo | Qué verifica |
| --- | --- |
| `tests/test_trie.py` | LCP, costo del DFS = tokens de las aristas, optimalidad del DFS por fuerza bruta (6!), DFS = sort lexicográfico, entrada por la rama de la caché |
| `tests/test_schedulers.py` | Determinismo del simulador, k-LPM en sus extremos (= FCFS y = LPM), rama de urgencia de DFS-EDF |
| `tests/test_dfs_edf_r.py` | Lema 1 en 200 casos aleatorios, contraejemplo cuando un prompt es prefijo de otro, I1 (la factible gana a la de más reutilización), holgura con tokens recalculados, rama de urgencia, I2 (todas se atienden una vez bajo sobrecarga), I3 (determinismo), reducción a LPM en batch con el mínimo de tokens, EDF = FCFS con W uniforme |
| `tests/test_metrics.py` | EM, F1 y acuerdo |

## Referencias

1. L. Zheng et al. *SGLang: Efficient Execution of Structured Language Model Programs.* arXiv:2312.07104, 2024.
2. Dexter et al. *LLM Query Scheduling with Prefix Reuse and Latency Constraints.* arXiv:2502.04677, 2025.
3. J. Kleinberg y É. Tardos. *Algorithm Design.* Addison-Wesley, 2005, §4.2.
4. P. Rajpurkar et al. *SQuAD: 100,000+ Questions for Machine Comprehension of Text.* EMNLP, 2016.
5. llama.cpp, https://github.com/ggml-org/llama.cpp
