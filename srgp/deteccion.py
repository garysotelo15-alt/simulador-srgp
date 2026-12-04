# -*- coding: utf-8 -*-
"""
Capa de deteccion del SRGP (C2 simulado + C3 filtro de Kalman extendido + regla de estabilidad).
Mismo codigo que la validacion de la capa del modelo (Capitulo 5 de la tesis, srgp_validacion.py),
reutilizado aqui para que cada mesa del salon tenga su propia curva de consumo y su propia alerta.
"""
import numpy as np

DT = 1.0      # s por fotograma analizado
H = 4200      # horizonte por mesa (s): 70 min de consumo como maximo
THETA = 0.85  # umbral de nivel de consumo de la regla original

def generar(esc, semilla, n=None, con_c=False):
    rng = np.random.default_rng(semilla)
    n = n or esc["mesas"]
    t = np.arange(H, dtype=np.float32)[None, :]
    # duracion del plato principal: lognormal, media 20 min, CV 0.30 (supuesto), tope 50 min
    cv = 0.30; s2 = np.log(1 + cv**2)
    D = np.minimum(rng.lognormal(np.log(1200) - s2/2, np.sqrt(s2), n), 3000)
    # fraccion final consumida: plato limpio o con sobras
    sob = rng.random(n) < esc["p_sobras"]
    F = np.where(sob, rng.uniform(0.60, 0.92, n), rng.uniform(0.92, 1.00, n))
    # pausas (conversacion): 0 a 3 por mesa, 30 a 120 s
    activo = np.ones((n, H), dtype=bool)
    npa = rng.integers(0, 4, n)
    for k in range(3):
        ini = rng.uniform(0.15, 0.85, n) * D
        dur = rng.uniform(30, 120, n)
        m = (npa > k)[:, None] & (t >= ini[:, None]) & (t < (ini + dur)[:, None])
        activo &= ~m
    u = np.minimum(np.cumsum(activo, axis=1) / D[:, None], 1.0)
    fin = (u >= 1.0).argmax(axis=1).astype(np.float32)          # instante real de fin de consumo
    c = (F[:, None] * u**1.2).astype(np.float32)
    # error de C2: MAPE -> sigma relativa; mitad sesgo por mesa, mitad ruido por fotograma
    sig = esc["mape"] * np.sqrt(np.pi / 2)
    sb = sf = sig / np.sqrt(2)
    sesgo = rng.normal(0, sb, n)[:, None]
    z = c * (1 + sesgo + rng.normal(0, sf, (n, H))) + rng.normal(0, 0.02, (n, H))
    z = z.astype(np.float32)
    # oclusiones: episodios (inicio Bernoulli por fotograma, duracion geometrica)
    p_ini = esc["ocl_min"] / 60.0
    ini = rng.random((n, H)) < p_ini
    estado = np.zeros(n, dtype=np.int32); espurio = np.zeros(n, dtype=bool); val = np.zeros(n, dtype=np.float32)
    durs = rng.geometric(1.0 / esc["ocl_dur"], (n, H)); esp = rng.random((n, H)) < esc["p_esp"]; v_esp = rng.uniform(0.85, 1.0, (n, H))
    for k in range(H):
        nuevo = ini[:, k] & (estado == 0)
        estado = np.where(nuevo, durs[:, k], estado)
        espurio = np.where(nuevo, esp[:, k], espurio); val = np.where(nuevo, v_esp[:, k], val)
        oc = estado > 0
        z[:, k] = np.where(oc, np.where(espurio, val, np.nan), z[:, k])
        estado = np.maximum(estado - 1, 0)
    return (z, fin, c) if con_c else (z, fin)   # con_c=True devuelve tambien el consumo real, para graficar

def _primera(cond):
    """primer indice True por fila; -1 si ninguno"""
    a = cond.argmax(axis=1); return np.where(cond.any(axis=1), a, -1)

def det_ndem(z, theta=THETA, n_ok=14, m=15):
    """Linea base simple: 14 de los ultimos 15 fotogramas con lectura >= umbral."""
    ok = (np.nan_to_num(z, nan=0.0) >= theta).astype(np.int32)
    cs = np.cumsum(ok, axis=1); w = cs.copy(); w[:, m:] = cs[:, m:] - cs[:, :-m]
    return _primera(w >= n_ok)

def _decidir(nivel, tasa, valido, par, meseta=True, salud=True):
    """Motor de decision comun. Regla de estabilidad: el consumo deja de avanzar (|tasa| < r0) durante
    h_alto s si el nivel filtrado >= theta, o durante h_bajo s si esta entre 0.5 y theta (posible pausa o sobras).
    Con meseta=False se usa el criterio original del diseno: nivel >= theta en 14 de 15 fotogramas.
    salud=True: bandera de senal degradada (menos de 30 % de lecturas validas en 120 s) que bloquea la alerta."""
    theta, r0, h_alto, h_bajo = par["theta"], par["r0"], par["h_alto"], par["h_bajo"]
    n, T = nivel.shape
    cnt_niv = np.zeros(n, np.int32); buf = np.zeros((n, 15), bool); cnt_mes = np.zeros(n, np.int32)
    alerta = np.full(n, -1, np.int32); degr = np.zeros(n, bool)
    vcs = np.cumsum(valido, axis=1)
    for k in range(T):
        nk = nivel[:, k]
        if meseta:
            quieto = (nk >= 0.5) & (np.abs(tasa[:, k]) < r0)
            cnt_mes = np.where(quieto, cnt_mes + 1, 0)
            cond = ((nk >= theta) & (cnt_mes >= h_alto)) | (cnt_mes >= h_bajo)
        else:
            nv = nk >= theta
            cnt_niv += nv.astype(np.int32) - buf[:, k % 15]; buf[:, k % 15] = nv
            cond = cnt_niv >= 14
        if salud and k >= 120:
            mala = (vcs[:, k] - vcs[:, k - 120]) / 120.0 < 0.30
            degr |= mala; cond = cond & ~mala
        alerta = np.where((alerta < 0) & cond, k, alerta)
    return alerta, degr

def filtro_ekf(z, q_v=2e-9, mape_dis=0.15, puerta=3.0):
    """EKF de 2 estados en espacio logit: x=[l, v], consumo c=sigmoide(l). Medicion no lineal h(x)=sigmoide(l).
    Puerta de innovacion (3 sigma) para rechazar lecturas espurias por oclusion."""
    n, T = z.shape
    l = np.full(n, np.log(0.05 / 0.95)); v = np.full(n, 4.0 / 1200.0)
    p11 = np.full(n, 1.0); p12 = np.zeros(n); p22 = np.full(n, (4.0 / 1200.0) ** 2)
    sf = mape_dis * np.sqrt(np.pi / 2) / np.sqrt(2)
    niv = np.zeros((n, T), np.float32); tas = np.zeros((n, T), np.float32); rech = np.zeros(n, np.int32)
    for k in range(T):
        # prediccion
        l = l + v * DT
        p11 = p11 + 2 * DT * p12 + DT * DT * p22 + 1e-7; p12 = p12 + DT * p22; p22 = p22 + q_v
        s = 1.0 / (1.0 + np.exp(-l)); h = s * (1 - s)
        zk = z[:, k]; ok = ~np.isnan(zk)
        R = (sf * s) ** 2 + 0.02 ** 2
        S = h * h * p11 + R; inn = np.where(ok, zk - s, 0.0)
        acepta = ok & ((np.abs(inn) <= puerta * np.sqrt(S)) | (rech > 20))
        rech = np.where(ok & ~acepta, rech + 1, np.where(acepta, 0, rech))
        k1 = np.where(acepta, p11 * h / S, 0.0); k2 = np.where(acepta, p12 * h / S, 0.0)
        l = l + k1 * inn; v = v + k2 * inn
        p22 = p22 - k2 * h * p12; p12 = p12 - k1 * h * p12; p11 = p11 - k1 * h * p11
        l = np.clip(l, -6, 8); v = np.clip(v, -0.01, 0.05)
        s = 1.0 / (1.0 + np.exp(-l))
        niv[:, k] = s; tas[:, k] = s * (1 - s) * v
    return niv, tas


def detectar(esc, semilla, n, par, usar_ekf=True, guardar_curvas=False, paso=30):
    """Genera n curvas de consumo con lecturas ruidosas y devuelve, por mesa:
    fin real del consumo (s desde que se sirve), instante de alerta (s, -1 si no hay) y bandera de senal degradada.
    usar_ekf=False aplica la regla original sin filtro (14 de 15 lecturas sobre el umbral): sirve como ablacion."""
    z, fin, c = generar(esc, semilla, n, con_c=True)
    if usar_ekf:
        niv, tas = filtro_ekf(z, par["q_v"])
        alerta, degr = _decidir(niv, tas, ~np.isnan(z), par)
    else:
        niv = np.where(np.isnan(z), 0.0, z); alerta = det_ndem(z, par["theta"]); degr = np.zeros(n, bool)
    out = dict(fin=fin.astype(float), alerta=alerta.astype(float), degradada=degr, consumo_final=c.max(axis=1).astype(float))
    if guardar_curvas:
        k = np.arange(0, H, paso)
        out["curva_real"] = np.round(c[:, k], 3); out["curva_ekf"] = np.round(niv[:, k], 3)
        lec = z[:, k]; out["curva_lectura"] = np.round(np.where(np.isnan(lec), -1, np.clip(lec, 0, 1.3)), 3)
    return out
