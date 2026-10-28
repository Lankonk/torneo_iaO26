"""Pruebas de la evaluación F2 (a mano): rango, simetrías, material y un caso hecho a mano.

Correr desde estudiantes/maquinas_del_trabajo/:
    ../../.venv/bin/python -m unittest herramientas.test_evaluacion -v
"""

import math
import unittest

import numpy as np
from motor import Estado

from evaluacion import (
    I_CARRERA,
    I_PATRONES,
    MAX_PEONES,
    N_BASE,
    N_PESOS,
    PESOS_F2,
    evaluar,
    patrones,
    rasgos,
)
from herramientas.posiciones import muestrear, posicion
from motor_rapido import desde_estado


def arreglos(blancas, negras, turno, puntos=(0, 0)):
    return desde_estado(posicion(blancas, negras, turno, puntos))


# Pesos de F2 con una tabla de patrones al azar: las simetrías deben valer con cualquier tabla.
PESOS_CON_PATRONES = np.concatenate(
    [PESOS_F2, np.random.default_rng(3).normal(0, 0.05, N_PESOS - I_PATRONES)]
)


def lista_de_patrones(tab, color):
    """(índice, signo) de cada peón, ordenados: para comparar sin importar el orden."""
    indices = np.empty(MAX_PEONES, np.int64)
    signos = np.empty(MAX_PEONES, np.int64)
    n = patrones(tab, color, indices, signos)
    return sorted(zip(indices[:n].tolist(), signos[:n].tolist(), strict=True))


def espejo_de_color(tab, pts, color):
    """Misma posición vista desde el otro lado: filas invertidas y colores cambiados."""
    nuevo = np.zeros_like(tab)
    for c in range(81):
        origen = (8 - c // 9) * 9 + c % 9
        nuevo[c] = {0: 0, 1: 2, 2: 1}[int(tab[origen])]
    return nuevo, pts[::-1].copy(), 1 - color


def espejo_lateral(tab):
    nuevo = np.zeros_like(tab)
    for c in range(81):
        nuevo[c] = tab[(c // 9) * 9 + 8 - c % 9]
    return nuevo


class PruebasEvaluacion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.posiciones = [desde_estado(e) for e in muestrear(2000, 2)]

    def test_rango(self):
        for tab, pts, color in self.posiciones:
            self.assertLessEqual(abs(evaluar(tab, pts, color, PESOS_F2)), 0.95)
        # Muchísima ventaja: el valor se queda en el tope (la banda de arriba es de victorias).
        tab, pts, color = arreglos(
            [f"{col}{fila}" for col in "abcdefghi" for fila in (6, 7)], ["a9"], "blancas", (2, 0)
        )
        self.assertEqual(evaluar(tab, pts, color, PESOS_F2), 0.95)
        self.assertEqual(evaluar(tab, pts, 1 - color, PESOS_F2), -0.95)

    def test_inicial(self):
        tab, pts, color = desde_estado(Estado.inicial())
        self.assertAlmostEqual(evaluar(tab, pts, color, PESOS_F2), math.tanh(0.05 / 2), delta=1e-12)

    def test_valor_a_mano(self):
        # Blancas d4 y e5 (e5 apoyado por d4), Negras e7; puntos 1–0.
        # x = turno 0.05 + material 0.30 + puntos 1.20 + apoyo 0.06 + avance (0.05+0.10−0.02)
        #     + carrera 0.15·12: Blancas necesitan 4+5 = 9 jugadas; Negras, con un solo peón,
        #       6+20+20 = 46; la diferencia (37) se topa en 12.
        tab, pts, color = arreglos(["d4", "e5"], ["e7"], "blancas", (1, 0))
        self.assertAlmostEqual(evaluar(tab, pts, 0, PESOS_F2), math.tanh(3.54 / 2), delta=1e-12)
        # Mismo tablero, mueven Negras: todo cambia de signo menos el turno.
        self.assertAlmostEqual(evaluar(tab, pts, 1, PESOS_F2), math.tanh(-3.44 / 2), delta=1e-12)

    def test_carrera(self):
        # Solo el peso de carrera: x = CARRERA · (m_rival − m_propio), donde m es la suma de
        # las distancias a la meta de los (3 − puntos) peones más adelantados.
        solo_carrera = np.zeros(N_PESOS)
        solo_carrera[I_CARRERA] = 0.1
        # Blancas (0 puntos): e8 a 1, a2 y b2 a 7 → m = 15. Negras (1 punto): e7 a 6 y
        # a8/h8 a 7 → los 2 mejores: m = 13.
        tab, pts, _ = arreglos(["e8", "a2", "b2"], ["e7", "a8", "h8"], "blancas", (0, 1))
        self.assertAlmostEqual(evaluar(tab, pts, 0, solo_carrera), math.tanh(-0.2 / 2), delta=1e-12)
        self.assertAlmostEqual(evaluar(tab, pts, 1, solo_carrera), math.tanh(0.2 / 2), delta=1e-12)
        # Sin peones suficientes para anotar lo que falta: la diferencia se topa en 12 jugadas.
        tab, pts, _ = arreglos(["e6"], ["a8", "b8", "c8"], "blancas")
        self.assertAlmostEqual(evaluar(tab, pts, 0, solo_carrera), math.tanh(-1.2 / 2), delta=1e-12)

    def test_sin_tabla_es_como_tabla_en_cero(self):
        # Pesos sin tabla (más rápidos) dan exactamente lo mismo que con la tabla toda en cero.
        en_cero = np.concatenate([PESOS_F2, np.zeros(N_PESOS - I_PATRONES)])
        for tab, pts, color in self.posiciones:
            self.assertEqual(evaluar(tab, pts, color, PESOS_F2), evaluar(tab, pts, color, en_cero))

    def test_rasgos_reproducen_a_evaluar(self):
        # Para entrenar, la evaluación debe ser exactamente tanh(x / 2), recortada, con
        # x = pesos_base · rasgos + Σ signo · tabla[patrón] sobre los peones.
        salida = np.empty(N_BASE)
        pesos = PESOS_CON_PATRONES
        for tab, pts, color in self.posiciones:
            rasgos(tab, pts, color, salida)
            x = float(pesos[:N_BASE] @ salida)
            for indice, signo in lista_de_patrones(tab, color):
                x += signo * pesos[I_PATRONES + indice]
            esperado = min(max(math.tanh(x / 2), -0.95), 0.95)
            self.assertAlmostEqual(evaluar(tab, pts, color, pesos), esperado, delta=1e-12)

    def test_patron_a_mano(self):
        # Peón blanco en c4 (fila de avance 3, columna c): vecinos desde Blancas, en orden
        # adelante-izq b5 (propio=1), adelante c5 (rival=2), adelante-der d5, izq b4, der d4
        # (vacías), atrás-izq b3 (propio=1), atrás c3 (vacía), atrás-der d3 (rival=2).
        # patrón = 1·1 + 2·3 + 1·243 + 2·2187 = 4624; región = 3·5 + 2 = 17.
        tab, _, _ = arreglos(["c4", "b5", "b3"], ["c5", "d3"], "blancas")
        self.assertIn((17 * 3**8 + 4624, 1), lista_de_patrones(tab, 0))
        # Desde Negras, el mismo peón cuenta en contra.
        self.assertIn((17 * 3**8 + 4624, -1), lista_de_patrones(tab, 1))

    def test_patrones_simetricos(self):
        for tab, pts, color in self.posiciones[:500]:
            lista = lista_de_patrones(tab, color)
            tab2, _, color2 = espejo_de_color(tab, pts, color)
            self.assertEqual(lista_de_patrones(tab2, color2), lista)
            self.assertEqual(lista_de_patrones(espejo_lateral(tab), color), lista)

    def test_rasgos_a_mano(self):
        # Blancas d4, e5 (1 punto) contra Negras e7, desde Blancas.
        tab, pts, _ = arreglos(["d4", "e5"], ["e7"], "blancas", (1, 0))
        salida = np.empty(N_BASE)
        rasgos(tab, pts, 0, salida)
        esperado = np.zeros(N_BASE)
        esperado[[0, 1, 3, 4]] = [1, 1, 1, 1]  # material, punto 1, apoyo, turno
        esperado[5 + 3] += 1  # d4: avance 3
        esperado[5 + 4] += 1  # e5: avance 4
        esperado[5 + 2] -= 1  # e7 negro: avance 2
        esperado[I_CARRERA] = 12  # 46 − 9, topado en 12
        self.assertEqual(salida.tolist(), esperado.tolist())

    def test_simetria_de_color(self):
        for pesos in (PESOS_F2, PESOS_CON_PATRONES):
            for tab, pts, color in self.posiciones:
                v = evaluar(tab, pts, color, pesos)
                tab2, pts2, color2 = espejo_de_color(tab, pts, color)
                self.assertAlmostEqual(evaluar(tab2, pts2, color2, pesos), v, delta=1e-12)

    def test_simetria_lateral(self):
        for pesos in (PESOS_F2, PESOS_CON_PATRONES):
            for tab, pts, color in self.posiciones:
                v = evaluar(tab, pts, color, pesos)
                self.assertAlmostEqual(evaluar(espejo_lateral(tab), pts, color, pesos), v, delta=1e-12)

    def test_material(self):
        for tab, pts, color in self.posiciones:
            v = evaluar(tab, pts, color, PESOS_F2)
            propios = np.flatnonzero(tab == color + 1)
            rivales = np.flatnonzero(tab == 2 - color)
            if len(rivales) > 0:
                sin_rival = tab.copy()
                sin_rival[rivales[0]] = 0
                v_rival = evaluar(sin_rival, pts, color, PESOS_F2)
                self.assertGreaterEqual(v_rival, v - 1e-12)
                if -0.95 < v < 0.95:  # en los topes el recorte puede dejarlo igual
                    self.assertGreater(v_rival, v)
            if len(propios) > 1:  # con uno solo, quitarlo deja la posición terminal
                sin_propio = tab.copy()
                sin_propio[propios[0]] = 0
                self.assertLessEqual(evaluar(sin_propio, pts, color, PESOS_F2), v + 1e-12)


if __name__ == "__main__":
    unittest.main()
