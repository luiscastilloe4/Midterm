# Todo determinista: semillas fijas en cada experimento.
.PHONY: test sim bench llm figures all

test:
	python -m pytest -q tests

sim:            ## E1, E2 y E5: solo simulador, sin LLM
	python -m experiments.e1_ahorro_analitico
	python -m experiments.e2_trie_vs_sort
	python -m experiments.e5_tiempo_real

llm:            ## E3 y E4: requieren llama-server en 127.0.0.1:8080 y SQUAD=ruta/dev-v1.1.json
	python -m experiments.e3_validacion_llm $(SQUAD)
	python -m experiments.e4_calidad $(SQUAD)

bench:          ## E6 y E7: costo por decisión, EDF clásico, escalabilidad y determinismo
	python -m experiments.e6_costo_planificador
	python -m experiments.e7_clasico_escala

figures:
	python -m experiments.figures

all: test sim bench figures
