"""Actividad 1 - Difusión estacionaria con conductividad variable.

Genera, sin pasos manuales, todas las figuras y tablas del informe (CSV, Markdown y
LaTeX, que el informe reports/actividad1.tex incluye directamente):

1. Caso manufacturado (verificación): convergencia en L-inf y L2, orden
   observado, residuo algebraico y balance global, para la media armónica y la
   aritmética de k en las interfaces.
2. Comparación de solvers lineales: SciPy (spsolve), NumPy (LAPACK) y Thomas propio.
3. Caso físico: placa con gradiente funcional metal-cerámica, refrigerada en
   x = 0, expuesta a gases calientes en x = L y con absorción volumétrica de
   radiación.

Uso (desde la raíz del repositorio)::

    python examples/activity1_diffusion.py            # guarda en reports/actividad1/
    python examples/activity1_diffusion.py --show     # además abre las figuras
    python examples/activity1_diffusion.py --outdir otra/carpeta
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.ticker import NullFormatter

from minipde import (
    DirichletBC,
    ManufacturedSolution,
    RobinBC,
    StationaryDiffusionProblem,
    global_balance,
    l2_error,
    max_error,
    observed_order,
    solve_diffusion_1d,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTDIR = REPO_ROOT / "reports" / "actividad1"

MESHES = (21, 41, 81, 161)          # mallas exigidas por el enunciado
EXTRA_MESHES = (321, 641)           # refinamientos adicionales (régimen asintótico)
MEANS = ("harmonic", "arithmetic")
MEAN_LABEL = {"harmonic": "media armónica", "arithmetic": "media aritmética"}

# --------------------------------------------------------------------------- caso manufacturado
# Caso A: solo sirve para VERIFICAR el código. Cada elección busca que un posible
# fallo se note en el error o en el orden observado.
PI = np.pi
# L = 1 (adimensional): en verificación la escala no importa, solo cómo baja el
# error al refinar; con L = 1 el paso es simplemente h = 1/(N-1).
MMS_LENGTH = 1.0   # L [-]
# h = 2: positivo y de orden 1, para que k u' y h (u - u_inf) pesen parecido en la
# condición de Robin. Con h muy grande Robin se comportaría como Dirichlet y con
# h ~ 0 como un extremo aislado: en ambos casos un error en esa fila pasaría
# desapercibido.
MMS_H = 2.0        # coeficiente Robin [-]


def mms_case() -> ManufacturedSolution:
    """u(x) = 1 + sin(pi x) + x,  k(x) = 1 + x^2  en [0, 1] (adimensional).

    Por qué esta solución:

    * ``sin(pi x)``: suave (C-infinito) y NO polinómica. Si u fuera un polinomio
      de grado bajo, el esquema podría reproducirlo exactamente (error ~1e-15 en
      todas las mallas) y no se vería la convergencia ni el orden 2.
    * ``1 +``: hace u(0) = u0 = 1, distinto de 0, para que un fallo como olvidar
      poner u0 en el vector b no pase desapercibido.
    * ``+ x``: da un flujo claro en x = L (u'(1) = 1 - pi) y u(L) = 2, de modo que
      la fila de Robin interviene de verdad y no queda trivial.

    Por qué esta conductividad:

    * ``k = 1 + x^2``: variable (lo exige el enunciado), suave y siempre >= 1 > 0.
      Como k' = 2x es distinto de 0, se pone a prueba el término k'u' y la media
      de interfaz. Varía de forma moderada (de 1 a 2).

    q(x) y u_inf no se eligen: los calcula ``ManufacturedSolution`` a partir de
    u y k, para que u sea la solución exacta (u_inf = 3 - pi con h = 2).
    """
    return ManufacturedSolution(
        u=lambda x: 1.0 + np.sin(PI * x) + x,
        du=lambda x: PI * np.cos(PI * x) + 1.0,
        d2u=lambda x: -PI**2 * np.sin(PI * x),
        k=lambda x: 1.0 + x**2,
        dk=lambda x: 2.0 * x,
    )


# --------------------------------------------------------------------------- caso físico
@dataclass(frozen=True)
class GradedPlate:
    """Placa FGM metal (x=0) -> cerámica (x=L) con absorción de radiación.

    k(x) = k_c + (k_m - k_c) (1 - x/L)^p           [W/(m K)]
    q(x) = q0 exp(-(L - x)/delta)                   [W/m^3]

    Caso B: un escenario físico reconocible (el principio de las barreras térmicas
    de turbinas y motores) con valores redondos dentro de rangos reales. No es un
    caso documentado concreto. El contraste de conductividad 20:1 y la fuente q
    se eligen a propósito: el primero hace visible la diferencia entre la media
    armónica y la aritmética, y la segunda hace que el flujo varíe, de modo que
    el balance global no sea trivial y todos los términos de la ecuación intervengan.
    """

    # Espesor de 20 mm: típico de placas con gradiente funcional (de mm a cm).
    # Simplificación: una barrera térmica real es más fina (0.1 - 1 mm).
    length: float = 0.02        # m
    # Acero al carbono (k ~ 40-50). Los inoxidables y las superaleaciones de níquel
    # rondan 10-20.
    k_metal: float = 40.0       # W/(m K)
    # Circona estabilizada con itria, la cerámica de las barreras térmicas (k ~ 1-2.5).
    # Con k_metal da un contraste de 20:1, elegido para comparar las medias de interfaz.
    k_ceramic: float = 2.0      # W/(m K)
    # Ley de potencia habitual en materiales con gradiente (exponentes ~0.5-5);
    # 2 da una transición suave del metal a la cerámica.
    exponent: float = 2.0       # exponente de la ley de mezcla
    # El parámetro más libre: ajustado para que la radiación absorbida
    # (q0*delta ~ 4 kW/m^2) se vea en el flujo sin dominar sobre la convección (~78 kW/m^2).
    q0: float = 2.0e6           # W/m^3, absorción en la cara expuesta
    # Las cerámicas semitransparentes absorben la radiación en profundidades del
    # orden de milímetros (ley de Beer-Lambert).
    delta: float = 2.0e-3       # m, profundidad de penetración de la radiación
    # Cara metálica refrigerada por agua o aire.
    t_cooled: float = 30.0      # degC, cara refrigerada x = 0
    # Convección forzada de gases (h ~ 25-250): valor intermedio.
    h: float = 150.0            # W/(m^2 K), convección con los gases
    # Gases de combustión de hornos o escapes (~500-1000 degC), sin llegar a
    # condiciones extremas de turbina.
    t_gas: float = 800.0        # degC, temperatura de los gases

    def conductivity(self, x):
        s = 1.0 - np.asarray(x, float) / self.length
        return self.k_ceramic + (self.k_metal - self.k_ceramic) * s**self.exponent

    def source(self, x):
        return self.q0 * np.exp(-(self.length - np.asarray(x, float)) / self.delta)

    def source_integral(self) -> float:
        return self.q0 * self.delta * (1.0 - np.exp(-self.length / self.delta))

    def problem(self) -> StationaryDiffusionProblem:
        return StationaryDiffusionProblem(
            length=self.length,
            conductivity=self.conductivity,
            source=self.source,
            left=DirichletBC(self.t_cooled),
            right=RobinBC(h=self.h, u_inf=self.t_gas),
        )


# --------------------------------------------------------------------------- utilidades de salida
def write_table(rows: list[dict], header: list[str], path: Path, fmt: dict | None = None) -> str:
    """Guarda ``rows`` como CSV y Markdown y devuelve el texto Markdown."""
    fmt = fmt or {}
    with path.with_suffix(".csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=header, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    def cell(key, value):
        if value is None or value == "":
            return "—"
        if isinstance(value, str):
            return value
        return format(value, fmt.get(key, ".3e"))

    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in rows:
        lines.append("| " + " | ".join(cell(k, row.get(k)) for k in header) + " |")
    text = "\n".join(lines) + "\n"
    path.with_suffix(".md").write_text(text, encoding="utf-8")
    return text


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _sci(value, digits: int = 2, bound: str | None = None) -> str:
    """Número en notación científica para LaTeX: $3.72\\times10^{-3}$.

    ``bound="upper"`` redondea la mantisa hacia arriba y ``bound="lower"`` hacia
    abajo, para que las cotas que cita el informe ("inferiores a ...") sean
    ciertas: 5.14e-12 se escribe 6e-12 como cota superior, no 5e-12.
    """
    value = float(value)
    if bound is not None and value > 0.0:
        scale = 10.0 ** (math.floor(math.log10(value)) - digits)
        rounder = math.ceil if bound == "upper" else math.floor
        value = rounder(round(value / scale, 9)) * scale
    mantissa, exponent = f"{value:.{digits}e}".split("e")
    return f"${mantissa}\\times10^{{{int(exponent)}}}$"


def _fix(value, digits: int = 3) -> str:
    return "---" if value in ("", None) else f"{float(value):.{digits}f}"


def _tabular(colspec: str, header: list[str], rows: list[list[str]], rule_after=()) -> str:
    lines = [f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", " & ".join(header) + r" \\", "\\midrule"]
    for i, row in enumerate(rows):
        lines.append(" & ".join(row) + r" \\")
        if i in rule_after:
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def export_latex(tables: Path) -> None:
    """Escribe las tablas (``*.tex``) y los valores citados en el informe (``valores.tex``).

    El informe LaTeX (``reports/actividad1.tex``) los incluye con ``\\input``, de modo que
    volver a ejecutar este script y recompilar actualiza todos los números del informe.
    """
    n_req = len(MESHES)
    mms = {m: _read_csv(tables / f"tabla_mms_{m}.csv") for m in MEANS}
    res_key = "Residuo ‖Au−b‖₂"
    for mean, rows in mms.items():
        body = [[r["N"], f"{float(r['h']):.5f}", _sci(r["Error Linf"]), _fix(r["p Linf"]),
                 _sci(r["Error L2"]), _fix(r["p L2"]), _sci(r[res_key]), _sci(r["Balance (rel.)"])]
                for r in rows]
        header = ["$N$", "$h$", r"$E_\infty$", r"$p_\infty$", "$E_2$", "$p_2$",
                  r"$\|A\mathbf{u}-\mathbf{b}\|_2$", "Balance (rel.)"]
        (tables / f"tabla_mms_{mean}.tex").write_text(
            _tabular("rlllllll", header, body, rule_after=(n_req - 1,)), encoding="utf-8")

    sv = _read_csv(tables / "tabla_solvers.csv")
    body = [[r["N"], f"{float(r['t SciPy spsolve [ms]']):.2f}", f"{float(r['t NumPy solve [ms]']):.2f}",
             f"{float(r['t Thomas (propio) [ms]']):.2f}", _sci(r["dif. máx. vs SciPy NumPy solve"]),
             _sci(r["dif. máx. vs SciPy Thomas (propio)"]), _sci(r["residuo Thomas (propio)"])]
            for r in sv]
    header = ["$N$", "SciPy [ms]", "NumPy [ms]", "Thomas [ms]", "Dif. NumPy", "Dif. Thomas",
              "Residuo Thomas"]
    (tables / "tabla_solvers.tex").write_text(_tabular("rrrrlll", header, body), encoding="utf-8")

    fis = _read_csv(tables / "tabla_caso_fisico.csv")
    body = [[r["media"].replace("media ", ""), r["N"], f"{float(r['T(L) [C]']):.2f}",
             _sci(r["error vs ref. [C]"]), _fix(r["p"]), f"${float(r['F(0) [kW/m2]']):.3f}$",
             f"${float(r['F(L) [kW/m2]']):.3f}$", _sci(r["Balance discreto (rel.)"]),
             _sci(r["Balance vs int. exacta (rel.)"])] for r in fis]
    header = ["Media", "$N$", "$T(L)$ [°C]", "Error [°C]", "$p$", "$F(0)$ [kW/m²]",
              "$F(L)$ [kW/m²]", "Bal. discreto", r"Bal. vs $\int q$"]
    (tables / "tabla_caso_fisico.tex").write_text(
        _tabular("lrrlrrrll", header, body, rule_after=(n_req - 1,)), encoding="utf-8")

    harm, arit = mms["harmonic"], mms["arithmetic"]
    req = harm[1:n_req]
    fis_h = [r for r in fis if r["media"] == "media armónica"]
    fis_a = [r for r in fis if r["media"] == "media aritmética"]
    every_mms = harm + arit
    values = {
        "pInfMin": _fix(min(float(r["p Linf"]) for r in req), 4),
        "pInfMax": _fix(max(float(r["p Linf"]) for r in req), 4),
        "pLtwoMin": _fix(min(float(r["p L2"]) for r in req), 4),
        "pLtwoMax": _fix(max(float(r["p L2"]) for r in req), 4),
        "pInfFinest": _fix(harm[-1]["p Linf"], 4),
        "errInfHarm": _sci(harm[n_req - 1]["Error Linf"]),
        "errInfArit": _sci(arit[n_req - 1]["Error Linf"]),
        "resMax": _sci(max(float(r[res_key]) for r in every_mms), 0, "upper"),
        "resMin": _sci(min(float(r[res_key]) for r in every_mms), 0, "lower"),
        "balMax": _sci(max(float(r["Balance (rel.)"]) for r in every_mms), 0, "upper"),
        "solverDiffMax": _sci(max(max(float(r["dif. máx. vs SciPy NumPy solve"]),
                                      float(r["dif. máx. vs SciPy Thomas (propio)"])) for r in sv)),
        "tThomasMax": f"{float(sv[-1]['t Thomas (propio) [ms]']):.2f}",
        "tScipyMax": f"{float(sv[-1]['t SciPy spsolve [ms]']):.2f}",
        "tNumpyMax": f"{float(sv[-1]['t NumPy solve [ms]']):.1f}",
        "NMax": sv[-1]["N"],
        "TLfis": f"{float(fis_h[-1]['T(L) [C]']):.1f}",
        "FLfis": f"{abs(float(fis_h[-1]['F(L) [kW/m2]'])):.1f}",
        "Fzerofis": f"{abs(float(fis_h[-1]['F(0) [kW/m2]'])):.1f}",
        "errFisHarm": _sci(fis_h[0]["error vs ref. [C]"]),
        "errFisArit": _sci(fis_a[0]["error vs ref. [C]"]),
        "resFis": _sci(max(float(r["Residuo"]) for r in fis), 0, "upper"),
    }
    text = "% Generado por examples/activity1_diffusion.py: no editar a mano.\n" + "".join(
        f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in values.items())
    (tables / "valores.tex").write_text(text, encoding="utf-8")


def savefig(fig, path: Path) -> None:
    fig.savefig(path.with_suffix(".png"), dpi=200, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")


# --------------------------------------------------------------------------- 1. verificación
def manufactured_study(tables: Path) -> dict:
    ms = mms_case()
    problem = ms.problem(MMS_LENGTH, MMS_H)
    results = {}
    for mean in MEANS:
        rows, hs, e_inf, e_l2 = [], [], [], []
        for n in MESHES + EXTRA_MESHES:
            sol = solve_diffusion_1d(problem, n, mean=mean)
            exact = ms.u(sol.x)
            bal = global_balance(sol, problem)
            hs.append(sol.dx)
            e_inf.append(max_error(sol.u, exact))
            e_l2.append(l2_error(sol.x, sol.u, exact))
            rows.append({"N": n, "h": sol.dx, "Error Linf": e_inf[-1], "Error L2": e_l2[-1],
                         "Residuo ‖Au−b‖₂": sol.residual, "Balance (rel.)": bal.relative_defect})
        p_inf, p_l2 = observed_order(hs, e_inf), observed_order(hs, e_l2)
        for i, row in enumerate(rows):
            row["p Linf"] = "" if i == 0 else float(p_inf[i - 1])
            row["p L2"] = "" if i == 0 else float(p_l2[i - 1])
        header = ["N", "h", "Error Linf", "p Linf", "Error L2", "p L2",
                  "Residuo ‖Au−b‖₂", "Balance (rel.)"]
        text = write_table(rows, header, tables / f"tabla_mms_{mean}",
                           {"N": "d", "h": ".5f", "p Linf": ".4f", "p L2": ".4f"})
        print(f"\nCaso manufacturado ({MEAN_LABEL[mean]})\n{text}")
        results[mean] = {"h": np.array(hs), "inf": np.array(e_inf), "l2": np.array(e_l2)}
    results["problem"], results["ms"] = problem, ms
    return results


def solver_comparison(problem: StationaryDiffusionProblem, tables: Path) -> None:
    rows = []
    for n in MESHES + EXTRA_MESHES:
        ref = solve_diffusion_1d(problem, n, method="sparse_direct")
        row = {"N": n}
        for method, label in (("sparse_direct", "SciPy spsolve"), ("dense_direct", "NumPy solve"),
                              ("thomas", "Thomas (propio)")):
            times = []
            for _ in range(5):
                t0 = time.perf_counter()
                sol = solve_diffusion_1d(problem, n, method=method)
                times.append(time.perf_counter() - t0)
            row[f"t {label} [ms]"] = 1e3 * min(times)
            if method != "sparse_direct":
                row[f"dif. máx. vs SciPy {label}"] = float(np.max(np.abs(sol.u - ref.u)))
            row[f"residuo {label}"] = sol.residual
        rows.append(row)
    header = list(rows[0].keys())
    fmt = {"N": "d"} | {k: ".3f" for k in header if k.startswith("t ")}
    text = write_table(rows, header, tables / "tabla_solvers", fmt)
    print(f"\nComparación de solvers lineales (caso manufacturado)\n{text}")


def plot_manufactured(res: dict, figs: Path, plt) -> None:
    ms, problem = res["ms"], res["problem"]

    # Figura 1: solución numérica frente a la manufacturada y error puntual.
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    xf = np.linspace(0.0, MMS_LENGTH, 400)
    ax1.plot(xf, ms.u(xf), "k-", lw=1.5, label="exacta $u(x)=1+\\sin(\\pi x)+x$")
    sol = solve_diffusion_1d(problem, 21)
    ax1.plot(sol.x, sol.u, "o", ms=5, mfc="none", color="C0", label="numérica, N = 21")
    ax1.set_xlabel("x [-]")
    ax1.set_ylabel("u [-]")
    ax1.set_title("Solución manufacturada (media armónica)")
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    for i, n in enumerate(MESHES):
        sol = solve_diffusion_1d(problem, n)
        ax2.semilogy(sol.x[1:], np.abs(sol.u - ms.u(sol.x))[1:], color=f"C{i}", label=f"N = {n}")
    ax2.set_xlabel("x [-]")
    ax2.set_ylabel("$|u_i - u(x_i)|$ [-]")
    ax2.set_title("Error puntual")
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend()
    fig.tight_layout()
    savefig(fig, figs / "fig1_mms_solucion")

    # Figura 2: convergencia log-log con recta de referencia h^2.
    # En ejes logarítmicos E = C h^p es una recta de pendiente p: la pendiente
    # (ajuste por mínimos cuadrados de log E frente a log h en las mallas
    # exigidas) es el orden observado y se muestra en la leyenda.
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    markers = {"inf": "o", "l2": "s"}
    names = {"inf": "$L^\\infty$", "l2": "$L^2$"}
    n_req = len(MESHES)
    for mean, style in (("harmonic", "-"), ("arithmetic", "--")):
        for norm in ("inf", "l2"):
            slope = np.polyfit(np.log(res[mean]["h"][:n_req]), np.log(res[mean][norm][:n_req]), 1)[0]
            ax.loglog(res[mean]["h"], res[mean][norm], style, marker=markers[norm],
                      mfc="none" if mean == "arithmetic" else None,
                      label=f"{names[norm]}, {MEAN_LABEL[mean]} (pendiente p = {slope:.2f})")
    h = res["harmonic"]["h"]
    ref = res["harmonic"]["inf"][0] * 1.6 * (h / h[0]) ** 2
    ax.loglog(h, ref, "k:", lw=1.5, label="referencia $\\propto h^2$ (pendiente 2)")
    ax.axvspan(h[n_req - 1] * 0.97, h[0] * 1.03, color="0.9", zorder=0,
               label="mallas exigidas (N=21–161)")
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("h [-]  (escala log)")
    ax.set_ylabel("error E [-]  (escala log)")
    ax.set_title("Convergencia en malla (caso manufacturado)\npendiente en log-log = orden p")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    savefig(fig, figs / "fig2_convergencia")


# --------------------------------------------------------------------------- 3. caso físico
def physical_study(plate: GradedPlate, tables: Path, figs: Path, plt) -> None:
    problem = plate.problem()
    n_ref = (MESHES[0] - 1) * 256 + 1   # 5121 nodos, anidada con todas las mallas
    reference = solve_diffusion_1d(problem, n_ref)

    rows, hs, errs = [], [], []
    for mean in MEANS:
        hs_m, errs_m = [], []
        for n in MESHES:
            sol = solve_diffusion_1d(problem, n, mean=mean)
            stride = (n_ref - 1) // (n - 1)
            err = max_error(sol.u, reference.u[::stride])
            bal_d = global_balance(sol, problem)
            bal_e = global_balance(sol, problem, plate.source_integral())
            hs_m.append(sol.dx)
            errs_m.append(err)
            rows.append({"media": MEAN_LABEL[mean], "N": n, "h [mm]": 1e3 * sol.dx,
                         "T(0) [C]": sol.u[0], "T(L) [C]": sol.u[-1], "T max [C]": sol.u.max(),
                         "error vs ref. [C]": err,
                         "F(0) [kW/m2]": 1e-3 * bal_d.flux_left,
                         "F(L) [kW/m2]": 1e-3 * bal_d.flux_right,
                         "Residuo": sol.residual, "Balance discreto (rel.)": bal_d.relative_defect,
                         "Balance vs int. exacta (rel.)": bal_e.relative_defect})
        p = observed_order(hs_m, errs_m)
        for i, row in enumerate(rows[-len(MESHES):]):
            row["p"] = "" if i == 0 else float(p[i - 1])
        hs.append(hs_m)
        errs.append(errs_m)
    header = ["media", "N", "h [mm]", "T(L) [C]", "T max [C]", "error vs ref. [C]", "p",
              "F(0) [kW/m2]", "F(L) [kW/m2]", "Residuo", "Balance discreto (rel.)",
              "Balance vs int. exacta (rel.)"]
    fmt = {"N": "d", "h [mm]": ".4f", "T(L) [C]": ".3f", "T max [C]": ".3f", "p": ".3f",
           "F(0) [kW/m2]": ".4f", "F(L) [kW/m2]": ".4f"}
    text = write_table(rows, header, tables / "tabla_caso_fisico", fmt)
    print(f"\nCaso físico (referencia: N = {n_ref}, media armónica)\n{text}")
    print(f"Integral exacta de q: {plate.source_integral():.4e} W/m^2")

    # Figura 3: coeficientes y perfil de temperatura.
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    xf = np.linspace(0.0, plate.length, 400)
    ax = axes[0]
    ax.plot(1e3 * xf, plate.conductivity(xf), "C0-")
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("k [W/(m·K)]", color="C0")
    ax.tick_params(axis="y", labelcolor="C0")
    ax2 = ax.twinx()
    ax2.plot(1e3 * xf, 1e-6 * plate.source(xf), "C3--")
    ax2.set_ylabel("q [MW/m³]", color="C3")
    ax2.tick_params(axis="y", labelcolor="C3")
    ax.set_title("Conductividad (—) y fuente (- -)")
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.plot(1e3 * reference.x, reference.u, "k-", lw=1.5, label=f"referencia N = {n_ref}")
    for mean, mk in (("harmonic", "o"), ("arithmetic", "s")):
        sol = solve_diffusion_1d(problem, MESHES[0], mean=mean)
        ax.plot(1e3 * sol.x, sol.u, mk, mfc="none", label=f"N = {MESHES[0]}, {MEAN_LABEL[mean]}")
    ax.axhline(plate.t_gas, color="C3", ls=":", lw=1)
    ax.text(0.5, plate.t_gas - 45, f"$T_\\infty$ = {plate.t_gas:.0f} °C", color="C3")
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("T [°C]")
    ax.set_title("Perfil de temperatura")
    ax.set_ylim(0, plate.t_gas + 50)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="center right")

    ax = axes[2]
    for i, mean in enumerate(MEANS):
        ax.loglog(1e3 * np.array(hs[i]), errs[i], "o-" if i == 0 else "s--",
                  mfc=None if i == 0 else "none", label=MEAN_LABEL[mean])
    h = 1e3 * np.array(hs[0])
    ax.loglog(h, errs[0][0] * 1.6 * (h / h[0]) ** 2, "k:", label="$\\propto h^2$")
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("h [mm]")
    ax.set_ylabel("$\\max|T_i - T_{ref}|$ [°C]")
    ax.set_title("Autoconvergencia (caso físico)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    savefig(fig, figs / "fig3_caso_fisico")

    # Figura 4: flujo de calor y balance global.
    sol = solve_diffusion_1d(problem, 161)
    bal = global_balance(sol, problem)
    xm = 0.5 * (sol.x[:-1] + sol.x[1:])
    flux_faces = -sol.k_faces * np.diff(sol.u) / sol.dx
    xs = np.concatenate(([0.0], xm, [plate.length]))
    fs = np.concatenate(([bal.flux_left], flux_faces, [bal.flux_right]))
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    ax.plot(1e3 * xs, 1e-3 * fs, "C0.-", ms=3, label="$F=-k\\,dT/dx$ (N = 161)")
    cumulative = bal.flux_left + plate.q0 * plate.delta * (
        np.exp(-(plate.length - xs) / plate.delta) - np.exp(-plate.length / plate.delta))
    ax.plot(1e3 * xs, 1e-3 * cumulative, "k--", lw=1,
            label="$F(0)+\\int_0^x q\\,ds$ (exacta)")
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("flujo de calor [kW/m²]")
    ax.set_title("Flujo de calor (negativo: hacia la cara refrigerada)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    ax.text(0.03, 0.42,
            f"F(L) − F(0) = {1e-3 * (bal.flux_right - bal.flux_left):.4f} kW/m²\n"
            f"∫q dx (trapecios) = {1e-3 * bal.source_integral:.4f} kW/m²\n"
            f"defecto relativo = {bal.relative_defect:.1e}",
            transform=ax.transAxes, fontsize=8,
            bbox={"boxstyle": "round", "fc": "white", "ec": "0.7"})
    fig.tight_layout()
    savefig(fig, figs / "fig4_flujo_balance")


# --------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR,
                        help="carpeta de salida (por defecto reports/actividad1)")
    parser.add_argument("--show", action="store_true", help="mostrar las figuras al terminar")
    args = parser.parse_args(argv)

    # Las tablas usan caracteres como "‖" o "∞": se fuerza UTF-8 para que el script no falle
    # cuando la salida no es una consola UTF-8 (Git Bash, tuberías o redirección a un archivo
    # en Windows, donde Python usaría cp1252 y lanzaría UnicodeEncodeError).
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figs, tables = args.outdir / "figuras", args.outdir / "tablas"
    figs.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)

    res = manufactured_study(tables)
    solver_comparison(res["problem"], tables)
    plot_manufactured(res, figs, plt)
    physical_study(GradedPlate(), tables, figs, plt)
    export_latex(tables)

    print(f"\nFiguras guardadas en: {figs}")
    print(f"Tablas guardadas en:  {tables}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
