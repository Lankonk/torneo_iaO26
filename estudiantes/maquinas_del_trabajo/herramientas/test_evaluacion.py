"""Pruebas de la evaluación F2 (a mano): rango, simetrías, material y un caso hecho a mano.

Correr desde estudiantes/maquinas_del_trabajo/:
    ../../.venv/bin/python -m unittest herramientas.test_evaluacion -v
"""

import math
import unittest

import numpy as np
from motor import Estado

from evaluacion import PESOS_F2, evaluar
from herramientas.posiciones import muestrear, posicion
from motor_rapido import desde_estado


def arreglos(blancas, negras, turno, puntos=(0, 0)):
    return desde_estado(posicion(blancas, negras, turno, puntos))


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
        tab, pts, color = arreglos(["d4", "e5"], ["e7"], "blancas", (1, 0))
        self.assertAlmostEqual(evaluar(tab, pts, 0, PESOS_F2), math.tanh(1.74 / 2), delta=1e-12)
        # Mismo tablero, mueven Negras: todo cambia de signo menos el turno.
        self.assertAlmostEqual(evaluar(tab, pts, 1, PESOS_F2), math.tanh(-1.64 / 2), delta=1e-12)

    def test_simetria_de_color(self):
        for tab, pts, color in self.posiciones:
            v = evaluar(tab, pts, color, PESOS_F2)
            tab2, pts2, color2 = espejo_de_color(tab, pts, color)
            self.assertAlmostEqual(evaluar(tab2, pts2, color2, PESOS_F2), v, delta=1e-12)

    def test_simetria_lateral(self):
        for tab, pts, color in self.posiciones:
            v = evaluar(tab, pts, color, PESOS_F2)
            self.assertAlmostEqual(evaluar(espejo_lateral(tab), pts, color, PESOS_F2), v, delta=1e-12)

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
