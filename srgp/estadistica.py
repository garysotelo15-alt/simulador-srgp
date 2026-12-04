# -*- coding: utf-8 -*-
"""Calibración, comparación pareada y cartas de control (SciPy)."""
import numpy as np, pandas as pd
from scipy import stats, optimize

from .salon import receptividad
from .parametros import LOCAL


def calibrar(delays_min, perdida=0.20, conversion=LOCAL["conversion"], p_ofrece=1.0):
    """Calibra la curva de receptividad con dos datos de la tesis:
    - tau: el modo actual pierde 'perdida' de la conversión posible por llegar tarde (Voleo, 2024: 15 a 25 %).
      Se resuelve mean(receptividad(d, tau)) = 1 - perdida con los tiempos de contacto simulados del modo actual.
    - p_max: con ese tau, la conversión del modo actual reproduce el 31 % real (Tabla A2)."""
    d = np.asarray(delays_min, float); d = d[~np.isnan(d)]
    f = lambda tau: float(np.mean(receptividad(d, tau))) - (1 - perdida)
    lo, hi = 0.05, 500.0
    if f(lo) > 0:   tau = lo
    elif f(hi) < 0: tau = hi
    else:           tau = optimize.brentq(f, lo, hi)
    p_max = conversion / ((1 - perdida) * p_ofrece)
    return dict(tau=tau, p_max=min(p_max, 1.0), rec_media=float(np.mean(receptividad(d, tau))), n=len(d))


def ic(x, conf=0.95):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; n = len(x)
    if n < 2: return (float(np.mean(x)) if n else np.nan, np.nan, np.nan)
    m = x.mean(); h = stats.t.ppf((1 + conf) / 2, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return float(m), float(m - h), float(m + h)


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); run = 0.0; k = len(p)
    for i, j in enumerate(o):
        run = max(run, (k - i) * p[j]); adj[j] = min(1.0, run)
    return adj


def comparar(df, metricas, a="Actual", b="SRGP"):
    """Comparación pareada por semilla (números aleatorios comunes): IC 95 % de la diferencia,
    Shapiro-Wilk para elegir t pareada o Wilcoxon, tamaño del efecto dz y corrección de Holm."""
    filas = []
    for met, nombre in metricas.items():
        x = df[df.sistema == a].sort_values("semilla")[met].to_numpy(float)
        y = df[df.sistema == b].sort_values("semilla")[met].to_numpy(float)
        dif = y - x; ok = ~np.isnan(dif); dif = dif[ok]
        if len(dif) < 3 or np.allclose(dif, dif[0]):
            filas.append(dict(indicador=nombre, actual=np.nanmean(x), srgp=np.nanmean(y), dif=np.nanmean(dif), dif_inf=np.nan, dif_sup=np.nan, prueba="—", p=np.nan, efecto=np.nan)); continue
        sw = stats.shapiro(dif).pvalue
        if sw > 0.05: p = stats.ttest_rel(y[ok], x[ok]).pvalue; prueba = "t pareada"
        else:         p = stats.wilcoxon(dif).pvalue; prueba = "Wilcoxon"
        m_, lo, hi = ic(dif)
        filas.append(dict(indicador=nombre, actual=float(np.mean(x[ok])), srgp=float(np.mean(y[ok])), dif=m_, dif_inf=lo, dif_sup=hi,
                          prueba=prueba, shapiro_p=sw, p=p, efecto=float(dif.mean() / dif.std(ddof=1))))
    T = pd.DataFrame(filas)
    T["p_holm"] = holm(T["p"].fillna(1.0))
    return T


def tamano_efecto_txt(d):
    a = abs(d)
    return "nulo" if a < 0.2 else "pequeño" if a < 0.5 else "mediano" if a < 0.8 else "grande"


def suficiencia(x):
    m, lo, hi = ic(x)
    return float(100 * (hi - m) / abs(m)) if m else np.nan


def carta_xbar(grupos_ref, grupos):
    """Carta X-barra con límites de fase I calculados sobre los turnos de referencia (modo actual).
    grupos: lista de arreglos (un turno = un subgrupo de mesas)."""
    xbar = np.array([np.nanmean(g) for g in grupos_ref]); sds = np.array([np.nanstd(g, ddof=1) for g in grupos_ref])
    ns = np.array([np.sum(~np.isnan(g)) for g in grupos_ref])
    centro = float(np.average(xbar, weights=ns)); sigma = float(np.sqrt(np.average(sds ** 2, weights=ns - 1)))
    filas = []
    for g in grupos:
        n = np.sum(~np.isnan(g)); filas.append(dict(valor=float(np.nanmean(g)), lcs=centro + 3 * sigma / np.sqrt(n), lci=max(0.0, centro - 3 * sigma / np.sqrt(n)), centro=centro))
    return pd.DataFrame(filas)


def carta_p(ref_conv, ref_n, conv, n):
    pbar = float(np.sum(np.asarray(ref_conv) * np.asarray(ref_n)) / np.sum(ref_n))
    n = np.asarray(n, float); s = np.sqrt(pbar * (1 - pbar) / n)
    return pd.DataFrame(dict(valor=conv, centro=pbar, lcs=pbar + 3 * s, lci=np.maximum(0, pbar - 3 * s)))
