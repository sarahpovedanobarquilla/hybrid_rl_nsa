# Hybrid RL + NSA

Proyecto de Aprendizaje Automático Bioinspirado (APBIO), Universidad de Vigo, curso 2025–2026.

Este repositorio implementa un sistema híbrido original que combina:

- **Deep Q-Network (DQN)** como algoritmo de aprendizaje por refuerzo
- **Negative Selection Algorithm (NSA)** como componente bioinspirado inspirado en sistemas inmunes

El componente bioinspirado interviene en la **estrategia de exploración** del agente, modificando dinámicamente la exploración en función de la novedad del estado.

---

## Estructura del proyecto

```text
.
├── analyze_heatmap.py
├── analyze_results.py
├── analyze_sweeps.py
├── plot_main_results.py
├── plot_results.py
├── plot_sweeps.py
├── run_heatmap.py
├── run_seeds.py
├── run_sweeps.py
├── train.py
├── requirements.txt
├── README.md
├── configs/
│   ├── baseline.yaml
│   ├── hybrid.yaml
│   ├── final_hybrid.yaml
│   ├── sweeps/
│   └── heatmap/
├── figures/
├── logs/
├── report/
└── src/
    ├── __init__.py
    ├── dqn_agent.py
    ├── env_utils.py
    ├── exploration.py
    ├── immune_nsa.py
    ├── logger.py
    ├── q_network.py
    ├── replay_buffer.py
    ├── trainer.py
    └── utils.py
````

---

## Requisitos

* Python 3.11
* Windows, Linux o macOS
* CPU suficiente para ejecutar múltiples experimentos
* Se recomienda ejecutar con el equipo conectado a corriente

---

## Instalación

Crear e instalar dependencias:

```bash
pip install -r requirements.txt
```

---

## Configuraciones principales

* `configs/baseline.yaml`
  DQN baseline sin módulo bioinspirado.

* `configs/hybrid.yaml`
  Híbrido DQN + NSA con configuración inicial.

* `configs/final_hybrid.yaml`
  Híbrido DQN + NSA con la mejor configuración encontrada en los barridos.

---

## Entrenamiento de un experimento individual

### Baseline

```bash
python train.py --config configs/baseline.yaml --seed 0
```

### Híbrido inicial

```bash
python train.py --config configs/hybrid.yaml --seed 0
```

### Modelo final

```bash
python train.py --config configs/final_hybrid.yaml --seed 0
```

---

## Ejecutar 5 semillas

### Baseline

```bash
python run_seeds.py --config configs/baseline.yaml --start_seed 0 --num_seeds 5
```

### Híbrido inicial

```bash
python run_seeds.py --config configs/hybrid.yaml --start_seed 0 --num_seeds 5
```

### Modelo final

```bash
python run_seeds.py --config configs/final_hybrid.yaml --start_seed 0 --num_seeds 5
```

---

## Reproducir el experimento principal

El experimento principal del proyecto consiste en comparar:

* `baseline_dqn`
* `hybrid_dqn_nsa`

ambos con 5 semillas.

### Comandos

```bash
python run_seeds.py --config configs/baseline.yaml --start_seed 0 --num_seeds 5
python run_seeds.py --config configs/hybrid.yaml --start_seed 0 --num_seeds 5
python plot_results.py
```

---

## Barridos de hiperparámetros

Se realizaron tres barridos obligatorios:

* hiperparámetro de RL: `learning rate`
* hiperparámetro bioinspirado: `distance_threshold`
* hiperparámetro estructural: `max_detectors`

### Ejecutar todos los sweeps

```bash
python run_sweeps.py
```

### Analizar sweeps

```bash
python analyze_sweeps.py
python plot_sweeps.py
```

---

## Heatmap de sensibilidad

Se realizó una rejilla 3x3 con:

* `distance_threshold ∈ {0.15, 0.25, 0.35}`
* `max_detectors ∈ {16, 32, 64}`

### Ejecutar heatmap

```bash
python run_heatmap.py
```

### Analizar heatmap

```bash
python analyze_heatmap.py
```

---

## Regenerar todas las figuras

El script maestro para regenerar las figuras y tablas resumen es:

```bash
python plot_results.py
```

Este script ejecuta internamente:

* `plot_main_results.py`
* `analyze_results.py`
* `analyze_sweeps.py`
* `plot_sweeps.py`
* `analyze_heatmap.py`

y deja los resultados en la carpeta `figures/`.

---

## Salida esperada

Tras ejecutar los experimentos y el script maestro, deberían generarse:

### Logs

En `logs/`:

* un `.csv` por semilla para cada experimento
* carpetas separadas para baseline, híbrido, modelo final, sweeps y heatmap

### Figuras y tablas

En `figures/`:

* `return_comparison.png`
* `success_comparison.png`
* `episode_time_comparison.png`
* `hybrid_novelty.png`
* `hybrid_detectors.png`
* `sweep_lr_convergence.png`
* `sweep_distance_convergence.png`
* `sweep_detectors_convergence.png`
* `sweep_lr_efficiency.png`
* `sweep_distance_efficiency.png`
* `sweep_detectors_efficiency.png`
* `heatmap_convergence.png`
* y varios `.csv` resumen con métricas por semilla y por experimento

---

## Tiempo aproximado de ejecución

Los tiempos dependen del equipo, pero como referencia aproximada:

* un entrenamiento individual de 500 episodios: varios minutos
* 5 semillas de un experimento: del orden de decenas de minutos
* todos los sweeps: varias horas
* heatmap completo: varias horas
* regeneración de figuras desde logs ya existentes: pocos segundos o minutos

Para la comprobación, se recomienda no relanzar todo si los logs ya existen; basta con regenerar figuras con:

```bash
python plot_results.py
```

---

## Descripción breve del método

El agente usa una red DQN para aproximar valores Q.

El módulo NSA mantiene detectores en el espacio de estados y estima una puntuación de novedad. Esa puntuación modifica la exploración efectiva del agente, aumentando la probabilidad de explorar cuando el estado actual se considera más novedoso.

La mejor configuración encontrada en los experimentos fue:

* `learning rate = 0.0005`
* `distance_threshold = 0.35`
* `max_detectors = 16`

---

## Reproducibilidad

Todos los experimentos guardan:

* un archivo `.csv` por semilla
* métricas de retorno
* éxito por episodio
* variables diagnósticas del componente bioinspirado
* tiempos de ejecución

Las figuras del informe pueden regenerarse a partir de esos registros en bruto.

---

## Notas

* No cerrar la terminal ni suspender el equipo durante ejecuciones largas.
* Ejecutar preferiblemente con el portátil enchufado.
* Si alguna carpeta de `logs/` ya existe, los archivos de la misma semilla se sobrescribirán al volver a ejecutar el mismo experimento.

---

## Autoría

Trabajo realizado por Sarah Povedano Barquilla para la asignatura Aprendizaje Automático Bioinspirado (APBIO), Universidad de Vigo.

````