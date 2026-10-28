"""Pruebas de la arena local (partidas en proceso, con reloj y dados propios).

Correr desde estudiantes/maquinas_del_trabajo/:
    ../../.venv/bin/python -m unittest herramientas.test_arena -v
"""

import time
import unittest

from herramientas.arena import crear_jugador, partida


class SiempreIlegal:
    def preparar(self, config):
        pass

    def jugar(self, estado, tiempo_restante):
        return "a1-a1"


class Lento:
    """Juega la primera jugada legal, pero tarda más que todo su reloj."""

    def preparar(self, config):
        pass

    def jugar(self, estado, tiempo_restante):
        time.sleep(tiempo_restante + 0.01)
        return estado.jugadas()[0]


class PruebasArena(unittest.TestCase):
    def test_partida_contra_montecarlo_termina(self):
        r = partida(3, crear_jugador("nuestro"), crear_jugador("montecarlo"), reloj_s=4.0)
        self.assertIn(r.ganador, ("blancas", "negras"))
        self.assertEqual(r.motivo, "juego")
        self.assertGreater(r.plies, 10)

    def test_autojuego_con_pesos_distintos(self):
        a = crear_jugador("nuestro", {"APOYO": 0.2})
        b = crear_jugador("nuestro")
        r = partida(4, a, b, reloj_s=4.0)
        self.assertEqual(r.motivo, "juego")

    def test_jugada_ilegal_pierde(self):
        r = partida(5, SiempreIlegal(), crear_jugador("montecarlo"), reloj_s=4.0)
        self.assertEqual((r.ganador, r.motivo, r.plies), ("negras", "ilegal", 0))

    def test_pasarse_del_reloj_pierde(self):
        r = partida(6, crear_jugador("montecarlo"), Lento(), reloj_s=0.05)
        self.assertEqual((r.ganador, r.motivo), ("blancas", "reloj"))

    def test_pesos_desde_archivo(self):
        import tempfile
        from pathlib import Path

        import numpy as np

        with tempfile.TemporaryDirectory() as carpeta:
            archivo = Path(carpeta) / "pesos.npz"
            from evaluacion import N_PESOS

            pesos = np.arange(N_PESOS, dtype=np.float64) / 1e6
            np.savez(archivo, pesos=pesos)
            jugador = crear_jugador("nuestro", {"APOYO": 9.0}, archivo)
            esperado = pesos.copy()
            esperado[3] = 9.0  # los cambios por nombre se aplican encima del archivo
            self.assertEqual(jugador.pesos.tolist(), esperado.tolist())

    def test_peso_desconocido_es_error(self):
        with self.assertRaises(ValueError):
            crear_jugador("nuestro", {"NO_EXISTE": 1.0})


if __name__ == "__main__":
    unittest.main()
