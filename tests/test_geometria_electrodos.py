import unittest
import numpy as np
from tools.geometria_electrodos import metricas_desde_malla


class GeometriaTest(unittest.TestCase):
    def test_cobertura_separacion_y_voronoi(self):
        # Distancias de tres nodos alineados, con dos electrodos extremos.
        dv = np.array([[0., 1., 2.], [2., 1., 0.]])
        vertices = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
        resultado = metricas_desde_malla(np.array([0, 1]), dv, np.array([[0., 2.], [2., 0.]]), np.ones(3), vertices, np.array([0, 1]), 1., np.array([2.]))
        self.assertAlmostEqual(resultado['cobertura_media'], 1 / 3)
        self.assertAlmostEqual(resultado['fill_distance'], 1.)
        self.assertAlmostEqual(resultado['separacion_minima'], 2.)
        self.assertAlmostEqual(resultado['vecino_medio'], 2.)
        self.assertAlmostEqual(resultado['cv_voronoi'], 1 / 3)
        self.assertEqual(resultado['fidelidad_distancias'], 0.)


if __name__ == '__main__':
    unittest.main()
