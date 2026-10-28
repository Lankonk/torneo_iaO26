"""Arena local: partidas en proceso y en paralelo, con reloj y dados propios.

Uso (desde estudiantes/maquinas_del_trabajo/):
    ../../.venv/bin/python -m herramientas.arena --partidas 40
    ../../.venv/bin/python -m herramientas.arena --peso APOYO=0.1 --rival nuestro

Juega «nuestro» bot (con sus pesos de `data/pesos.npz`, o los a mano de `evaluacion.py` si no
hay; otros con --pesos o cambiados con --peso) contra el rival: `montecarlo` (copia del bot de referencia) o `nuestro` (con --peso-rival). Las
partidas van en pares con la misma semilla y los colores invertidos, para quitar suerte.

Es para comparar versiones rápido; la verdad sobre reloj y memoria sigue siendo Docker
(`./torneo jugar`). Los combates se resuelven con un `random.Random` propio: nada que ver con
los dados del árbitro.
"""

import argparse
import random
import sys
import time
from collections import namedtuple
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from motor import Estado

import busqueda
from evaluacion import NOMBRES, PESOS_F2
from herramientas.rival_montecarlo import Montecarlo
from strategy import Bot, cargar_pesos

CARPETA = Path(__file__).resolve().parent.parent
Resultado = namedtuple("Resultado", ["ganador", "motivo", "plies", "reloj"])


class Nuestro:
    """Nuestro bot con pesos dados (adaptador para la arena)."""

    def __init__(self, pesos):
        self.pesos = pesos

    def preparar(self, config):
        self.bot = Bot(pesos=self.pesos)

    def jugar(self, estado, tiempo_restante):
        return self.bot.jugar(estado, tiempo_restante)


def crear_jugador(nombre: str, cambios: dict[str, float] | None = None, archivo=None):
    """`montecarlo` o `nuestro`: los pesos del bot (o los de `archivo` .npz) y los `cambios`."""
    if nombre == "montecarlo":
        return Montecarlo()
    pesos = np.load(archivo)["pesos"] if archivo is not None else cargar_pesos(CARPETA / "data")
    if pesos is None:
        pesos = PESOS_F2.copy()
    for clave, valor in (cambios or {}).items():
        if clave not in NOMBRES:
            raise ValueError(f"Peso desconocido: {clave}. Opciones: {', '.join(NOMBRES)}")
        pesos[NOMBRES.index(clave)] = valor
    return Nuestro(pesos)


def partida(semilla: int, blancas, negras, reloj_s: float = 30.0) -> Resultado:
    """Una partida completa. Pierde quien regresa una jugada ilegal o se pasa de su reloj."""
    rng = random.Random(semilla)
    jugadores = {"blancas": blancas, "negras": negras}
    for color, jugador in jugadores.items():
        jugador.preparar(
            SimpleNamespace(
                color=color, semilla=semilla, carpeta_datos=CARPETA / "data", reloj_s=reloj_s
            )
        )
    usado = {"blancas": 0.0, "negras": 0.0}
    estado = Estado.inicial()
    plies = 0
    while not estado.terminado():
        turno = estado.turno
        otro = "negras" if turno == "blancas" else "blancas"
        inicio = time.perf_counter()
        texto = str(jugadores[turno].jugar(estado, max(0.0, reloj_s - usado[turno])))
        usado[turno] += time.perf_counter() - inicio
        if usado[turno] > reloj_s:
            return Resultado(otro, "reloj", plies, usado)
        legales = {str(j): j for j in estado.jugadas()}
        if texto not in legales:
            return Resultado(otro, "ilegal", plies, usado)
        jugada = legales[texto]
        gana = rng.random() < estado.prob_ataque(jugada) if estado.es_ataque(jugada) else None
        estado = estado.aplicar(jugada, gana)
        plies += 1
    return Resultado(estado.ganador(), "juego", plies, usado)


def _jugar(trabajo) -> tuple[bool, str, int, float]:
    """(¿ganó nuestro?, motivo, plies, reloj que usó nuestro) de una partida de la serie."""
    semilla, nuestro_con_blancas, cambios, rival, cambios_rival, reloj_s, factor, archivos = trabajo
    busqueda.FACTOR_ITERACION = factor  # en este proceso (también al rival, si es nuestro)
    nuestro = crear_jugador("nuestro", cambios, archivos[0])
    otro = crear_jugador(rival, cambios_rival, archivos[1])
    color = "blancas" if nuestro_con_blancas else "negras"
    blancas, negras = (nuestro, otro) if nuestro_con_blancas else (otro, nuestro)
    r = partida(semilla, blancas, negras, reloj_s)
    return r.ganador == color, r.motivo, r.plies, r.reloj[color]


def _cambios(textos: list[str]) -> dict[str, float]:
    cambios = {}
    for texto in textos:
        nombre, _, valor = texto.partition("=")
        cambios[nombre] = float(valor)
    return cambios


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--partidas", type=int, default=40, help="total (se juegan en pares)")
    parser.add_argument("--procesos", type=int, default=6)
    parser.add_argument("--semilla", type=int, default=1)
    parser.add_argument("--reloj", type=float, default=30.0)
    parser.add_argument("--rival", choices=["montecarlo", "nuestro"], default="montecarlo")
    parser.add_argument("--peso", action="append", default=[], help="NOMBRE=valor (nuestro)")
    parser.add_argument("--peso-rival", action="append", default=[], help="NOMBRE=valor (rival)")
    parser.add_argument("--factor-iteracion", type=float, default=busqueda.FACTOR_ITERACION)
    parser.add_argument("--pesos", type=Path, help="pesos de nuestro (.npz de herramientas.entrenar)")
    parser.add_argument("--pesos-rival", type=Path, help="pesos del rival nuestro (.npz)")
    args = parser.parse_args(argv)

    cambios, cambios_rival = _cambios(args.peso), _cambios(args.peso_rival)
    crear_jugador("nuestro", cambios, args.pesos)  # valida antes de lanzar procesos
    trabajos = []
    for k in range(args.partidas // 2):
        semilla = args.semilla * 100_003 + k
        for con_blancas in (True, False):
            trabajos.append(
                (semilla, con_blancas, cambios, args.rival, cambios_rival, args.reloj,
                 args.factor_iteracion, (args.pesos, args.pesos_rival))
            )
    inicio = time.perf_counter()
    with Pool(args.procesos) as pool:
        resultados = pool.map(_jugar, trabajos)
    ganadas = sum(g for g, *_ in resultados)
    por_color = [sum(g for (g, *_), t in zip(resultados, trabajos) if t[1] == b) for b in (True, False)]
    raras = [m for _, m, *_ in resultados if m != "juego"]
    print(
        f"nuestro {ganadas} – {len(resultados) - ganadas} {args.rival}"
        f" ({100 * ganadas / len(resultados):.0f} %; con blancas {por_color[0]},"
        f" con negras {por_color[1]}) · plies promedio"
        f" {sum(p for _, _, p, _ in resultados) / len(resultados):.0f} · reloj nuestro máx"
        f" {max(r for *_, r in resultados):.1f} s · {time.perf_counter() - inicio:.0f} s"
    )
    if raras:
        print(f"⚠ partidas que no terminaron por el juego: {raras}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
