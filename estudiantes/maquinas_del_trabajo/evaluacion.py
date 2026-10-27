"""Evaluación de una posición (F2): pesos puestos a mano, sin entrenar todavía.

Regresa `v = 2·P(ganar) − 1` desde el bando que mueve, con `P = σ(x)` y `x` una suma lineal
de rasgos (modelo logístico: nada de redes neuronales). Así la búsqueda bajo azar maximiza la
probabilidad de ganar, que es lo que cuenta en la liga.

Rasgos de F2 (s = bando que mueve, o = rival):
- material: peones de s menos peones de o;
- puntos: P(0) = 0, P(1) = PUNTO_1, P(2) = PUNTO_2 (anotar vale más que el peón que sale);
- avance: tabla por filas avanzadas desde la propia orilla (0–7);
- apoyo: suma de los apoyos (0, 1 o 2) de cada peón;
- turno: una constante a favor del que mueve.

El valor se recorta a ±0.95: de ahí para arriba solo caben victorias y derrotas seguras.
En F3a estos pesos se ajustan con regresión y se agregan más rasgos.
"""

import math

import numpy as np
from numba import njit

from motor_rapido import CASILLAS, LADO, VACIA, apoyo

N_PESOS = 13
I_MATERIAL = 0
I_PUNTO_1 = 1
I_PUNTO_2 = 2
I_APOYO = 3
I_TURNO = 4
I_AVANCE = 5  # 8 valores: filas avanzadas 0–7

TOPE = 0.95

PESOS_F2 = np.array(
    [
        0.30,  # material, por peón
        1.20,  # tener 1 punto
        3.00,  # tener 2 puntos
        0.06,  # por cada apoyo
        0.05,  # turno
        0.00, 0.00, 0.02, 0.05, 0.10, 0.18, 0.30, 0.50,  # avance 0–7
    ]
)


@njit
def _valor_puntos(puntos, pesos):
    if puntos == 0:
        return 0.0
    if puntos == 1:
        return pesos[I_PUNTO_1]
    return pesos[I_PUNTO_2]


@njit
def evaluar(tab, pts, color, pesos):
    """Valor en [−0.95, 0.95] para el bando `color`, que es el que mueve."""
    x = pesos[I_TURNO]
    for c in range(CASILLAS):
        pieza = tab[c]
        if pieza == VACIA:
            continue
        duenio = pieza - 1
        fila = c // LADO
        avance = fila if duenio == 0 else LADO - 1 - fila
        valor = (
            pesos[I_MATERIAL]
            + pesos[I_AVANCE + avance]
            + pesos[I_APOYO] * apoyo(tab, c, duenio)
        )
        if duenio == color:
            x += valor
        else:
            x -= valor
    x += _valor_puntos(pts[color], pesos) - _valor_puntos(pts[1 - color], pesos)
    v = math.tanh(x / 2.0)  # = 2·σ(x) − 1
    return min(max(v, -TOPE), TOPE)
