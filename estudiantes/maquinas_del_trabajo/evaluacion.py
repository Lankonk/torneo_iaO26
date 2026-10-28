"""Evaluación de una posición: rasgos con pesos y una tabla de patrones, entrenados.

Regresa `v = 2·P(ganar) − 1` desde el bando que mueve, con `P = σ(x)` y `x` una suma lineal
de rasgos (modelo logístico: nada de redes neuronales). Así la búsqueda bajo azar maximiza la
probabilidad de ganar, que es lo que cuenta en la liga.

Rasgos de F2 (s = bando que mueve, o = rival):
- material: peones de s menos peones de o;
- puntos: P(0) = 0, P(1) = PUNTO_1, P(2) = PUNTO_2 (anotar vale más que el peón que sale);
- avance: tabla por filas avanzadas desde la propia orilla (0–7);
- apoyo: suma de los apoyos (0, 1 o 2) de cada peón;
- turno: una constante a favor del que mueve;
- carrera: cuántas jugadas le faltan al rival menos cuántas nos faltan para anotar los puntos
  que quedan, contando solo los (3 − puntos) peones más cercanos a su meta. La última fila no
  defiende: gana quien junte primero sus peones cerca de la meta (diseño, § 1.5);
- patrones: una tabla con un valor por cada vecindario 3×3 posible de un peón (cada vecina
  vacía, propia o rival: 3⁸ = 6561), según su fila de avance y su columna (40 regiones). Se ve
  desde el dueño del peón y se refleja para que la columna quede a la izquierda, así que los
  dos colores y los dos lados comparten la tabla: 262 440 valores. Es solo buscar y sumar
  (una «tabla de patrones», permitida; el profesor fijó un máximo de ~40 MB).

El valor se recorta a ±0.95: de ahí para arriba solo caben victorias y derrotas seguras.

`PESOS_F2` son los pesos a mano, sin tabla. Los que usa el bot (rasgos y tabla) salen de una
regresión logística sobre partidas (`herramientas/entrenar.py`) y se leen de `data/pesos.npz`.
"""

import math

import numpy as np
from numba import njit

from motor_rapido import CASILLAS, LADO, PUNTOS_PARA_GANAR, VACIA, apoyo

N_BASE = 14  # pesos de los rasgos; después vienen los de la tabla de patrones
I_MATERIAL = 0
I_PUNTO_1 = 1
I_PUNTO_2 = 2
I_APOYO = 3
I_TURNO = 4
I_AVANCE = 5  # 8 valores: filas avanzadas 0–7
I_CARRERA = 13
NOMBRES = ["MATERIAL", "PUNTO_1", "PUNTO_2", "APOYO", "TURNO"] + [f"AVANCE_{k}" for k in range(8)]
NOMBRES += ["CARRERA"]
COLUMNAS_TABLA = 5  # columnas a–e (las de la derecha se reflejan)
PATRONES_POR_REGION = 3**8
N_PATRONES = 8 * COLUMNAS_TABLA * PATRONES_POR_REGION
I_PATRONES = N_BASE
N_PESOS = N_BASE + N_PATRONES
MAX_PEONES = 36
# Vecinas de un peón desde su dueño: adelante (izq, centro, der), a los lados, atrás.
DF = (1, 1, 1, 0, 0, -1, -1, -1)
DC = (-1, 0, 1, -1, 1, -1, 0, 1)


def _tablas_de_vecinas() -> tuple[np.ndarray, np.ndarray]:
    """vecinas[dueño, casilla, k]: casilla de la vecina k vista desde el dueño, y potencias:
    3^k, o 0 si esa vecina cae fuera del tablero (entonces vecinas apunta a la misma casilla y
    no suma nada). Así el código del vecindario se calcula sin preguntar por los bordes.

    En las columnas de la derecha ya viene reflejada (izquierda ↔ derecha). Se calculan una vez
    al importar: la evaluación no repite cuentas de filas, columnas y bordes en cada nodo.
    """
    vecinas = np.zeros((2, CASILLAS, 8), np.int64)
    potencias = np.zeros((2, CASILLAS, 8), np.int64)
    for duenio in (0, 1):
        adelante = 1 if duenio == 0 else -1
        for c in range(CASILLAS):
            fila, col = divmod(c, LADO)
            reflejo = 1 if col <= COLUMNAS_TABLA - 1 else -1
            for k in range(8):
                f2, c2 = fila + DF[k] * adelante, col + DC[k] * reflejo
                if 0 <= f2 < LADO and 0 <= c2 < LADO:
                    vecinas[duenio, c, k] = f2 * LADO + c2
                    potencias[duenio, c, k] = 3**k
                else:
                    vecinas[duenio, c, k] = c
    return vecinas, potencias


def _espejo_de_codigos() -> np.ndarray:
    """espejo[código]: el mismo vecindario reflejado (izquierda ↔ derecha)."""
    reflejada = (2, 1, 0, 4, 3, 7, 6, 5)  # la vecina k pasa a ser la vecina reflejada[k]
    espejo = np.zeros(PATRONES_POR_REGION, np.int64)
    for codigo in range(PATRONES_POR_REGION):
        digitos = [codigo // 3**k % 3 for k in range(8)]
        espejo[codigo] = sum(digitos[k] * 3 ** reflejada[k] for k in range(8))
    return espejo


VECINAS, POTENCIAS = _tablas_de_vecinas()
ESPEJO = _espejo_de_codigos()
# Lo que vale cada pieza en el código, según el dueño del peón: vacía 0, propia 1, rival 2.
VALOR_PIEZA = np.array([[0, 1, 2], [0, 2, 1]], np.int64)

TOPE = 0.95
SIN_PEON = 20  # distancia de un peón que no existe: no alcanzan los peones para anotar
TOPE_CARRERA = 12  # jugadas de ventaja en la carrera que todavía cuentan

PESOS_F2 = np.array(
    [
        0.30,  # material, por peón
        1.20,  # tener 1 punto
        3.00,  # tener 2 puntos
        0.06,  # por cada apoyo
        0.05,  # turno
        0.00, 0.00, 0.02, 0.05, 0.10, 0.18, 0.30, 0.50,  # avance 0–7
        0.15,  # carrera, por jugada de ventaja (medido en la arena: 0.15 > 0.3 > 0.6 > 0)
    ]
)  # sin tabla de patrones: esa sale del entrenamiento (N_PESOS valores en total)


@njit
def _valor_puntos(puntos, pesos):
    if puntos == 0:
        return 0.0
    if puntos == 1:
        return pesos[I_PUNTO_1]
    return pesos[I_PUNTO_2]


@njit
def _insertar(m0, m1, m2, d):
    """Las tres distancias más chicas (m0 ≤ m1 ≤ m2) después de ver una nueva, `d`."""
    if d < m0:
        return d, m0, m1
    if d < m1:
        return m0, d, m1
    if d < m2:
        return m0, m1, d
    return m0, m1, m2


@njit
def _patron(tab, c, duenio):
    """Lugar en la tabla de patrones del peón de `duenio` en la casilla `c`."""
    codigo = 0
    for k in range(8):  # número del vecindario 3×3 en base 3
        codigo += VALOR_PIEZA[duenio, tab[VECINAS[duenio, c, k]]] * POTENCIAS[duenio, c, k]
    col = c % LADO
    if col == COLUMNAS_TABLA - 1:  # columna central: el menor de los dos reflejos
        codigo = min(codigo, ESPEJO[codigo])
    fila = c // LADO
    avance = fila if duenio == 0 else LADO - 1 - fila
    columna = min(col, LADO - 1 - col)
    return (avance * COLUMNAS_TABLA + columna) * PATRONES_POR_REGION + codigo


@njit
def _jugadas_para_ganar(m0, m1, m2, puntos):
    """Mínimo de jugadas para anotar lo que falta con los peones más cercanos a la meta."""
    faltan = PUNTOS_PARA_GANAR - puntos
    total = m0
    if faltan >= 2:
        total += m1
    if faltan >= 3:
        total += m2
    return total


@njit
def evaluar(tab, pts, color, pesos):
    """Valor en [−0.95, 0.95] para el bando `color`, que es el que mueve.

    `pesos` trae N_BASE valores (sin tabla de patrones) o N_PESOS (con tabla). Sin tabla no se
    calculan los patrones: la evaluación va casi al doble de rápido.
    """
    con_tabla = len(pesos) > I_PATRONES
    x = pesos[I_TURNO]
    # Distancias a la meta de los 3 peones más adelantados, propios (a) y del rival (b).
    # np.int64 y no la constante sola: así numba compila los ayudantes una sola vez.
    a0 = a1 = a2 = np.int64(SIN_PEON)
    b0 = b1 = b2 = np.int64(SIN_PEON)
    for c in range(CASILLAS):
        pieza = tab[c]
        if pieza == VACIA:
            continue
        duenio = pieza - 1
        fila = c // LADO
        avance = fila if duenio == 0 else LADO - 1 - fila
        valor = (
            pesos[I_MATERIAL] + pesos[I_AVANCE + avance] + pesos[I_APOYO] * apoyo(tab, c, duenio)
        )
        if con_tabla:
            valor += pesos[I_PATRONES + _patron(tab, c, duenio)]
        distancia = LADO - 1 - avance  # jugadas para anotar con este peón
        if duenio == color:
            x += valor
            a0, a1, a2 = _insertar(a0, a1, a2, distancia)
        else:
            x -= valor
            b0, b1, b2 = _insertar(b0, b1, b2, distancia)
    x += _valor_puntos(pts[color], pesos) - _valor_puntos(pts[1 - color], pesos)
    carrera = _jugadas_para_ganar(b0, b1, b2, pts[1 - color]) - _jugadas_para_ganar(
        a0, a1, a2, pts[color]
    )
    x += pesos[I_CARRERA] * min(max(carrera, -TOPE_CARRERA), TOPE_CARRERA)
    v = math.tanh(x / 2.0)  # = 2·σ(x) − 1
    return min(max(v, -TOPE), TOPE)


@njit
def rasgos(tab, pts, color, salida):
    """Llena `salida` (N_BASE valores) con los rasgos de la posición desde el bando `color`.

    Es la otra cara de `evaluar`, junto con `patrones`: `evaluar = tanh(x / 2)`, recortado a
    ±0.95, con x = pesos[:N_BASE] · rasgos + Σ signo · pesos[I_PATRONES + índice].
    Sirve para entrenar los pesos con regresión logística (herramientas/entrenar.py); en la
    partida se usa `evaluar`, que suma directo y es más rápida.
    """
    salida[:] = 0.0
    salida[I_TURNO] = 1.0
    a0 = a1 = a2 = np.int64(SIN_PEON)
    b0 = b1 = b2 = np.int64(SIN_PEON)
    for c in range(CASILLAS):
        pieza = tab[c]
        if pieza == VACIA:
            continue
        duenio = pieza - 1
        fila = c // LADO
        avance = fila if duenio == 0 else LADO - 1 - fila
        signo = 1.0 if duenio == color else -1.0
        salida[I_MATERIAL] += signo
        salida[I_AVANCE + avance] += signo
        salida[I_APOYO] += signo * apoyo(tab, c, duenio)
        distancia = LADO - 1 - avance
        if duenio == color:
            a0, a1, a2 = _insertar(a0, a1, a2, distancia)
        else:
            b0, b1, b2 = _insertar(b0, b1, b2, distancia)
    for puntos, signo in ((pts[color], 1.0), (pts[1 - color], -1.0)):
        if puntos == 1:
            salida[I_PUNTO_1] += signo
        elif puntos >= 2:
            salida[I_PUNTO_2] += signo
    carrera = _jugadas_para_ganar(b0, b1, b2, pts[1 - color]) - _jugadas_para_ganar(
        a0, a1, a2, pts[color]
    )
    salida[I_CARRERA] = min(max(carrera, -TOPE_CARRERA), TOPE_CARRERA)


@njit
def patrones(tab, color, indices, signos):
    """Lugar en la tabla de cada peón (+1 propio, −1 rival desde `color`); regresa cuántos."""
    n = 0
    for c in range(CASILLAS):
        pieza = tab[c]
        if pieza == VACIA:
            continue
        duenio = pieza - 1
        indices[n] = _patron(tab, c, duenio)
        signos[n] = 1 if duenio == color else -1
        n += 1
    return n
