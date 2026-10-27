"""Bot «maquinas_del_trabajo» (fase F2): expectiminimax con nuestro propio motor en numba.

- `motor_rapido.py`: las reglas en numba, copiadas del motor oficial y validadas contra él.
- `busqueda.py`: negamax con alfa-beta, Star1 para los combates, tabla de transposición y
  profundización iterativa con corte por tiempo.
- `evaluacion.py`: probabilidad de ganar a partir de material, puntos, avance y apoyo.
- `reloj.py`: cuánto pensar en cada jugada sin tocar nunca la reserva.

Robustez: la jugada se verifica contra `estado.jugadas()` antes de regresarla y, si algo
falla, se usa una jugada de respaldo. Nunca se lanza una excepción hacia el árbitro.
"""

import time
import traceback

import numpy as np
from motor import Estado, reportar

from busqueda import crear_memoria, profundizar
from motor_rapido import desde_estado, texto_jugada
from reloj import presupuesto

memoria = None  # tabla de transposición y demás: se conserva toda la partida
segundos_preparar = 0.0
primera_jugada = True
ya_avisamos = False


def preparar(config):
    global memoria, segundos_preparar, primera_jugada, ya_avisamos
    inicio = time.perf_counter()
    memoria = crear_memoria()
    # Una búsqueda corta compila toda la búsqueda ahora (fuera del reloj de la partida).
    tab, pts, color = desde_estado(Estado.inicial())
    profundizar(memoria, tab, pts, color, blando=10.0, duro=10.0, prof_max=3)
    segundos_preparar = time.perf_counter() - inicio
    primera_jugada = True
    ya_avisamos = False


def jugar(estado, tiempo_restante):
    global primera_jugada, ya_avisamos
    legales = [str(j) for j in estado.jugadas()]
    if len(legales) == 1:
        return legales[0]
    try:
        tab, pts, color = desde_estado(estado)
        peones_propios = int(np.count_nonzero(tab == color + 1))
        blando, duro = presupuesto(tiempo_restante, peones_propios, int(pts.sum()))
        r = profundizar(memoria, tab, pts, color, blando, duro)
        jugada = texto_jugada(r.jugada)
        if jugada not in legales:
            raise RuntimeError(f"la búsqueda propuso {jugada}, que no es legal")
        # Lo que reportamos se ve con -v y en el visor (eval = probabilidad de ganar).
        datos = {"prof": r.prof, "nodos": r.nodos, "eval": round((r.valor + 1) / 2, 3)}
        if primera_jugada:
            datos["prep"] = round(segundos_preparar, 2)
            primera_jugada = False
        reportar(**datos)
        return jugada
    except Exception:
        if not ya_avisamos:  # una vez basta: la salida de cada partida tiene límite
            traceback.print_exc()
            ya_avisamos = True
    return respaldo(estado, legales)


def respaldo(estado, legales):
    """Jugada sin pensar: una que anota sin combate si la hay; si no, la primera legal."""
    meta = "9" if estado.turno == "blancas" else "1"
    for j in estado.jugadas():
        if str(j).endswith(meta) and not estado.es_ataque(j):
            return str(j)
    return legales[0]
