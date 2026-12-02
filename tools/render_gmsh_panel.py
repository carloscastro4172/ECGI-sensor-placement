"""Renderiza un panel con gmsh en un proceso propio (un init por proceso; repetir init/fltk en el mismo proceso deja paneles vacíos)."""
import sys
import numpy as np
import gmsh


def main(npz, salida):
    d = np.load(npz)
    V, F, vals = d['V'], d['F'], d['vals']
    gmsh.initialize(['', '-nopopup'])
    try:
        for opcion, valor in (('General.Terminal', 0), ('General.GraphicsWidth', 800), ('General.GraphicsHeight', 800),
                              ('General.RotationX', -90), ('General.RotationY', 0), ('General.RotationZ', 0),
                              ('General.Trackball', 0), ('View.ShowScale', 0)):
            gmsh.option.setNumber(opcion, valor)
        # Formato ST de gmsh: por cara, coordenadas componente a componente (x de los 3 nodos, y, z) y luego los 3 valores.
        datos = []
        for f, c in zip(F, vals):
            t = V[f]
            datos += list(t[:, 0]) + list(t[:, 1]) + list(t[:, 2]) + [c, c, c]
        v = gmsh.view.add('malla')
        gmsh.view.addListData(v, 'ST', len(F), datos)
        gmsh.view.option.setNumber(v, 'ShowElement', 1)
        gmsh.view.option.setNumber(v, 'ColormapNumber', 2)
        if d['tiene_puntos']:
            P = d['puntos']
            pv = gmsh.view.add('electrodos')
            gmsh.view.addListData(pv, 'SP', len(P), [x for p in P for x in list(p) + [0.0]])
            gmsh.view.option.setNumber(pv, 'PointType', 1)
            gmsh.view.option.setNumber(pv, 'PointSize', 16)
            # Mapa 5 con valor 0 = negro (probado); el rango fijo evita que el color dependa de los datos.
            gmsh.view.option.setNumber(pv, 'ColormapNumber', 5)
            gmsh.view.option.setNumber(pv, 'RangeType', 2)
            gmsh.view.option.setNumber(pv, 'CustomMin', 0)
            gmsh.view.option.setNumber(pv, 'CustomMax', 1)
            gmsh.view.option.setNumber(pv, 'ShowScale', 0)
        gmsh.fltk.initialize()
        gmsh.write(salida)
    finally:
        gmsh.finalize()


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
