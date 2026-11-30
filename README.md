# MiniPDE

Proyecto transversal de la asignatura **Métodos Numéricos en Ecuaciones
en Derivadas Parciales**.

## Objetivo

Desarrollar progresivamente un pequeño solver modular para ecuaciones
en derivadas parciales, aplicando:

- discretización espacial;
- condiciones de contorno;
- resolución de sistemas lineales y no lineales;
- integración temporal;
- análisis de estabilidad;
- verificación numérica;
- pruebas automatizadas;
- control de versiones con Git.

## Evolución prevista

| Versión | Contenido |
|---|---|
| v0.1 | Entorno, estructura, punto flotante y pruebas |
| v0.2 | Operadores de diferencias finitas |
| v0.3 | Ecuación de Poisson y condiciones de contorno |
| v0.4 | Solvers lineales y no lineales |
| v0.5 | Integradores temporales |
| v0.6 | Ecuación del calor |
| v0.7 | Ecuación de advección |
| v1.0 | Verificación, documentación y proyecto final |

## Instalación

### Crear el entorno virtual

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m pytest -q
```

En Linux/macOS el entorno se activa con `source .venv/bin/activate`.

## Ejemplos

```powershell
python examples/cancellation_demo.py
python examples/derivative_convergence.py
```

### v0.2
Operadores de diferencias finitas de segundo orden. Ejecute `python examples/derivative_convergence.py`.

### v0.3
Poisson 1D con Dirichlet y solución manufacturada. Ejecute `python examples/poisson_1d_dirichlet.py`.

### v0.4
Interfaz común `solve_linear_system`.

## Actividad 1 · Difusión estacionaria con conductividad variable

Resuelve

$$-\frac{d}{dx}\Big[k(x)\frac{du}{dx}\Big] = q(x),\quad 0<x<L,\qquad
u(0)=u_0,\qquad -k(L)\,u'(L) = h\,[u(L)-u_\infty]$$

con un esquema conservativo de volúmenes/diferencias finitas de segundo orden
(flujos en los puntos medios, media armónica o aritmética de `k` en las
interfaces, fila de Dirichlet en `x = 0` y balance en media celda con la
condición de Robin en `x = L`).

### Reproducir todos los resultados

```powershell
python -m pip install -e ".[dev]"
python -m pytest -q
python examples/activity1_diffusion.py
```

El script genera, sin pasos manuales:

| Salida | Contenido |
|---|---|
| `reports/actividad1/figuras/fig1_mms_solucion` | solución numérica frente a la manufacturada y error puntual |
| `reports/actividad1/figuras/fig2_convergencia` | error L∞ y L2 frente a h (log-log) con recta de referencia h² |
| `reports/actividad1/figuras/fig3_caso_fisico` | k(x), q(x), perfil de temperatura y autoconvergencia del caso físico |
| `reports/actividad1/figuras/fig4_flujo_balance` | flujo de calor y balance global |
| `reports/actividad1/tablas/*.csv`, `*.md`, `*.tex` | errores, orden observado, residuo, balance y comparación de solvers |
| `reports/actividad1/tablas/valores.tex` | números citados en el informe |

Cada figura se guarda en PNG (200 dpi) y PDF. Opciones: `--show` abre las
figuras y `--outdir <carpeta>` cambia la carpeta de salida.

### Informe técnico (LaTeX)

El informe `reports/actividad1.tex` incluye directamente las figuras y tablas
generadas por el script, así que basta con regenerarlas y recompilar:

```powershell
cd reports
pdflatex actividad1.tex
pdflatex actividad1.tex
```

Se compila dos veces para que se actualicen el índice y las referencias cruzadas.

### Organización del código

| Archivo | Responsabilidad |
|---|---|
| `src/minipde/mesh.py` | malla uniforme |
| `src/minipde/boundary_conditions.py` | `DirichletBC`, `RobinBC` y sus filas del sistema |
| `src/minipde/operators.py` | `interface_conductivity`, `diffusion_stencil` |
| `src/minipde/models/diffusion_stationary.py` | definición del problema, ensamblaje, resolución, flujos y balance global, solución manufacturada |
| `src/minipde/linear_solvers.py` | algoritmo de Thomas propio |
| `src/minipde/verification.py` | normas L∞ y L2 discreta, orden observado |
| `examples/activity1_diffusion.py` | estudio completo (casos, figuras y tablas) |
| `tests/test_diffusion_stationary.py` | ensamblaje, contornos, caso de referencia, orden, balance y solvers |

### Uso mínimo

```python
import numpy as np
from minipde import DirichletBC, RobinBC, StationaryDiffusionProblem, solve_diffusion_1d, global_balance

problem = StationaryDiffusionProblem(
    length=1.0,
    conductivity=lambda x: 1.0 + x**2,
    source=lambda x: np.ones_like(x),
    left=DirichletBC(0.0),
    right=RobinBC(h=5.0, u_inf=0.0),
)
sol = solve_diffusion_1d(problem, n=81, mean="harmonic", method="thomas")
print(sol.residual, global_balance(sol, problem).relative_defect)
```
