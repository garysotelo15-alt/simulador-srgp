# -*- coding: utf-8 -*-
"""Prepara los datos de una réplica (ambos sistemas, mismas mesas) para el gemelo digital animado."""
import json, os
import numpy as np
from .parametros import LOCAL
from .salon import muestras, simular

PASO = 30   # s entre puntos de la curva de consumo que se envían a la animación


def datos(cfg, semilla, inicio_min=12 * 60):
    m = muestras(cfg, semilla, guardar_curvas=True)
    sis = {}
    for s in ("SRGP", "Actual"):
        out, log = simular(cfg, semilla, s, m, registrar=True)
        sis[s] = log
    curvas = {}
    for i in range(m["n"]):
        k = min(m["curvas"]["curva_real"].shape[1], int(m["comer"][i] / PASO) + 16)
        curvas[i] = {c: m["curvas"]["curva_" + n][i, :k].tolist() for c, n in (("real", "real"), ("ekf", "ekf"), ("lec", "lectura"))}
    first = sis["SRGP"]
    return dict(inicio_min=inicio_min, duracion=cfg.dur, n_mozos=cfg.mozos, secciones=first["secciones"],
                mesas_salon=LOCAL["mesas_salon"], mesas_terraza=LOCAL["mesas_terraza"], anfitrionas=LOCAL["anfitrionas"],
                bartenders=LOCAL["bartenders"], cocina=LOCAL["cocina_personal"], paso_curva=PASO,
                sistemas={s: {k: v for k, v in L.items() if k in ("grupos", "mozos", "limpieza", "cocina", "barra")} for s, L in sis.items()},
                curvas=curvas)


def html(d):
    plantilla = open(os.path.join(os.path.dirname(__file__), "animacion.html"), encoding="utf-8").read()
    return plantilla.replace("__DATA__", json.dumps(d, separators=(",", ":")))
