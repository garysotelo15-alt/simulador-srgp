# -*- coding: utf-8 -*-
"""
Modelo de simulación de eventos discretos del salón (SimPy).

Entidades: grupos de comensales (uno por mesa).
Recursos: 70 mesas (salón primero, luego terraza), anfitrionas, cocina, barra, operarios de limpieza y mozos.
Cada mozo es un agente: atiende su cola de tareas por prioridad y, cuando está libre, hace la ronda de
vigilancia de su sección. Solo así, en el modo actual, se entera de que una mesa terminó.

Sistemas comparados con números aleatorios comunes (mismas llegadas, mismas comidas, mismas lecturas):
  "Actual"  la mesa terminada espera a que el mozo la note en su ronda o a que el comensal pida la cuenta.
  "SRGP"    además, el filtro de Kalman emite una alerta que entra a la cola del mozo con prioridad alta.
"""
import itertools
import numpy as np
import simpy
from scipy import stats

from . import deteccion
from .parametros import LOCAL, SUPUESTOS, PAR_EKF

VENTANA_PRE = 60.0     # s: una alerta hasta 60 s antes del fin real cuenta como acierto (Cap. 5)
VENTANA_POST = 300.0   # s: y hasta 300 s después


def receptividad(d_min, tau):
    """Fracción de la disposición a comprar que queda d minutos después del fin del consumo.
    Plena dentro de la ventana de 5 minutos y decae exponencialmente después (supuesto con forma
    de la literatura de distancia temporal; tau se calibra con la pérdida reactiva de 15 a 25 %)."""
    d = np.maximum(np.asarray(d_min, float), 0.0)
    return np.where(d <= LOCAL["meta_min"][1], 1.0, np.exp(-(d - LOCAL["meta_min"][1]) / tau))


def secciones(n_mesas, mozos):
    """Reparte las mesas en secciones contiguas, una por mozo (salón y terraza en orden)."""
    return [int(i * mozos // n_mesas) for i in range(n_mesas)]


class Config:
    def __init__(self, mesas_bloque, mozos, dur_min=240.0, deteccion=None, usar_ekf=True,
                 protocolo=True, p_max=0.39, tau=6.0, sup=None, ekf=None):
        self.mesas_bloque = mesas_bloque; self.mozos = mozos; self.dur = dur_min * 60.0
        self.det = deteccion; self.usar_ekf = usar_ekf; self.protocolo = protocolo
        self.p_max = p_max; self.tau = tau
        self.s = dict(SUPUESTOS, **(sup or {})); self.ekf = ekf or PAR_EKF


def muestras(cfg, semilla, guardar_curvas=False):
    """Sortea todo lo aleatorio de cada grupo antes de simular: ambos sistemas usan exactamente lo mismo."""
    r = np.random.default_rng(semilla); s = cfg.s
    # Llegadas: proceso de Poisson no homogéneo con forma de campana dentro del turno (adelgazamiento)
    # λ(t) = c · forma(t), con forma entre 0.55 y 1.0 (pico a mitad del turno); el promedio de forma es 0.775,
    # de modo que el número esperado de llegadas es exactamente mesas_bloque.
    lam_max = cfg.mesas_bloque / (cfg.dur * 0.775)
    t, llegadas = 0.0, []
    while True:
        t += r.exponential(1 / lam_max)
        if t > cfg.dur: break
        forma = 0.55 + 0.45 * np.sin(np.pi * t / cfg.dur) ** 2
        if r.random() < forma:
            llegadas.append(t)
    llegadas = np.array(llegadas)
    n = len(llegadas)
    det = deteccion.detectar(cfg.det, semilla, max(n, 1), cfg.ekf, usar_ekf=cfg.usar_ekf, guardar_curvas=guardar_curvas)
    lg = lambda m, cv, k: stats.lognorm(s=np.sqrt(np.log(1 + cv ** 2)), scale=m / np.sqrt(1 + cv ** 2)).rvs(size=k, random_state=r)
    ex = lambda m, k: stats.expon(scale=m).rvs(size=k, random_state=r)
    base = LOCAL["ticket"] - LOCAL["precio_postre"] * LOCAL["conversion"]
    return dict(
        n=n, llegada=llegadas, personas=r.choice([1, 2, 2, 3, 3, 4, 4, 4, 5, 6], n),
        menu=ex(s["menu_min"] * 60, n), cocina=lg(s["cocina_min"] * 60, 0.25, n),
        comer=det["fin"][:n], alerta=det["alerta"][:n], degradada=det["degradada"][:n],
        paciencia=lg(s["paciencia_cuenta_min"] * 60, 0.5, n), sobremesa=ex(s["sobremesa_min"] * 60, n),
        postre=lg(s["comer_postre_min"] * 60, 0.3, n), barra=lg(s["barra_min"] * 60, 0.3, n),
        f_tarea=lg(1.0, 0.25, (n, 6)), u_acepta=r.random(n), u_ofrece=r.random(n),
        ticket_base=lg(base, s["ticket_cv"], n), curvas={k: v[:n] for k, v in det.items() if k.startswith("curva")},
    )


def simular(cfg, semilla, sistema, m=None, registrar=False, devolver_d=False):
    """Una réplica (un turno). sistema: 'Actual' o 'SRGP'. Devuelve métricas y, si registrar, el log de eventos."""
    m = m or muestras(cfg, semilla); s = cfg.s
    env = simpy.Environment(); r = np.random.default_rng(10_000 + semilla)   # sorteos internos de la ronda
    n_m = LOCAL["mesas_salon"] + LOCAL["mesas_terraza"]
    sec = secciones(n_m, cfg.mozos)
    mesas = simpy.PriorityStore(env)
    for i in range(n_m): mesas.put(simpy.PriorityItem(0 if i < LOCAL["mesas_salon"] else 1, i))
    anfitriona = simpy.Resource(env, LOCAL["anfitrionas"]); cocina = simpy.Resource(env, s["cocina_cap"])
    barra = simpy.Resource(env, LOCAL["bartenders"]); limpieza = simpy.Resource(env, 2)
    tareas = [simpy.PriorityStore(env) for _ in range(cfg.mozos)]
    seq = itertools.count()
    ocupante = [None] * n_m                         # grupo sentado en cada mesa
    G = [dict(id=i, mesa=-1, estado="llegando", contactado=False) for i in range(m["n"])]
    ocupado = np.zeros(cfg.mozos); log_mozo = []; log_limp = []; log_cocina = []; log_barra = []
    p_of = 1.0 if (sistema == "SRGP" and cfg.protocolo) else s["p_ofrece"]

    def pedir(w, prio, tipo, g, dur):
        done = env.event()
        tareas[w].put(simpy.PriorityItem((prio, next(seq)), dict(tipo=tipo, g=g, dur=dur, done=done)))
        return done

    def contactar(g, via):
        """El mozo está en la mesa después del fin del consumo: hace la oferta (o no) y registra el contacto."""
        gg = G[g]; gg["contactado"] = True
        d = max(0.0, env.now - (gg["t_servido"] + m["comer"][g])) / 60.0   # fin real del consumo
        gg.update(t_contacto=env.now, d_contacto=d, via=via)
        ofrece = m["u_ofrece"][g] < p_of
        p = cfg.p_max * float(receptividad(d, cfg.tau)) if ofrece else 0.0
        gg["acepta"] = bool(m["u_acepta"][g] < p); gg["ofrecido"] = bool(ofrece)
        gg["ev_contacto"].succeed()

    def hacer(w, t):
        g = t["g"]; gg = G[g]; t0 = env.now
        yield env.timeout(s["caminar_s"]); tipo = t["tipo"]; dur = t["dur"]
        if tipo == "alerta":
            if gg["contactado"] or gg["estado"] not in ("comiendo", "terminó"):
                tipo, dur = "alerta ya atendida", 0.0
            elif env.now < gg["t_servido"] + m["comer"][g] - VENTANA_PRE:
                tipo, dur = "visita en falso", s["t_visita_falsa_min"] * 60
            else:
                contactar(g, "alerta")
        elif tipo == "cuenta":
            if not gg["contactado"]: contactar(g, "cuenta")
            if not gg["acepta"]: dur += s["t_cobro_min"] * 60      # cobra en la misma visita
        yield env.timeout(dur * m["f_tarea"][g, 5] if dur else 0)
        ocupado[w] += env.now - t0
        if registrar: log_mozo.append([w, round(t0), round(env.now), gg["mesa"], tipo])
        t["done"].succeed()

    def ronda(w):
        """Agente mozo: tareas por prioridad; si no hay, vigila su sección mesa por mesa."""
        mias = [i for i in range(n_m) if sec[i] == w]; k = 0
        while True:
            if tareas[w].items:
                it = yield tareas[w].get(); yield env.process(hacer(w, it.item)); continue
            ocupadas = [i for i in mias if ocupante[i] is not None]
            if not ocupadas:
                get = tareas[w].get(); res = yield get | env.timeout(60)
                if get.triggered: yield env.process(hacer(w, get.value.item))
                else: get.cancel()
                continue
            mesa = ocupadas[k % len(ocupadas)]; k += 1; t0 = env.now
            get = tareas[w].get(); res = yield get | env.timeout(s["ronda_s"])
            if get.triggered:
                yield env.process(hacer(w, get.value.item)); continue
            get.cancel()
            if registrar: log_mozo.append([w, round(t0), round(env.now), mesa, "ronda"])
            g = ocupante[mesa]
            if g is not None and G[g]["estado"] == "terminó" and not G[g]["contactado"] and r.random() < s["p_nota"]:
                t1 = env.now; contactar(g, "ronda")
                yield env.timeout(s["t_oferta_min"] * 60 * m["f_tarea"][g, 4]); ocupado[w] += env.now - t1
                if registrar: log_mozo.append([w, round(t1), round(env.now), mesa, "oferta"])

    def alerta(g, t_al):
        yield env.timeout(t_al)
        G[g]["t_alerta"] = env.now
        yield pedir(sec[G[g]["mesa"]], 1, "alerta", g, s["t_oferta_min"] * 60)

    def grupo(g):
        gg = G[g]; f = m["f_tarea"][g]
        gg["ev_contacto"] = env.event()
        yield env.timeout(m["llegada"][g]); gg["t_llegada"] = env.now; gg["estado"] = "en cola"
        get = mesas.get(); res = yield get | env.timeout(s["paciencia_ingreso_min"] * 60)
        if not get.triggered:
            get.cancel(); gg.update(estado="se fue", t_salida=env.now); return
        mesa = get.value.item; gg["mesa"] = mesa; ocupante[mesa] = g; w = sec[mesa]; gg["mozo"] = w
        with anfitriona.request() as rq:
            yield rq; yield env.timeout(45)
        gg.update(t_sentado=env.now, estado="mirando la carta")
        yield env.timeout(m["menu"][g]); gg["estado"] = "pidiendo"
        yield pedir(w, 2, "pedido", g, s["t_pedido_min"] * 60 * f[0]); gg.update(t_pedido=env.now, estado="cocina")
        with cocina.request() as rq:
            yield rq; t0 = env.now; yield env.timeout(m["cocina"][g])
            if registrar: log_cocina.append([round(t0), round(env.now), mesa])
        gg["estado"] = "por servir"
        yield pedir(w, 2, "servir", g, s["t_servir_min"] * 60 * f[1])
        gg.update(t_servido=env.now, estado="comiendo"); comer = m["comer"][g]
        if sistema == "SRGP" and m["alerta"][g] >= 0:
            env.process(alerta(g, m["alerta"][g]))
        yield env.timeout(comer); gg.update(t_fin=env.now, estado="terminó")
        if not gg["contactado"]:
            res = yield gg["ev_contacto"] | env.timeout(m["paciencia"][g])
            if not gg["contactado"]:
                gg["estado"] = "pide la cuenta"; gg["t_cuenta"] = env.now
                yield pedir(w, 2, "cuenta", g, 0.0)
        if gg["acepta"]:
            gg["estado"] = "postre en barra"
            with barra.request() as rq:
                yield rq; t0 = env.now; yield env.timeout(m["barra"][g])
                if registrar: log_barra.append([round(t0), round(env.now), mesa])
            yield pedir(w, 2, "servir postre", g, s["t_postre_min"] * 60 * f[2])
            gg["estado"] = "postre"; yield env.timeout(m["postre"][g])
            gg["estado"] = "pide la cuenta"; gg.setdefault("t_cuenta", env.now)
            yield pedir(w, 2, "cobro", g, s["t_cobro_min"] * 60 * f[3])
        elif gg.get("via") != "cuenta":
            gg["estado"] = "sobremesa"; yield env.timeout(m["sobremesa"][g])
            gg["estado"] = "pide la cuenta"; gg["t_cuenta"] = env.now
            yield pedir(w, 2, "cobro", g, s["t_cobro_min"] * 60 * f[3])
        gg.update(t_salida=env.now, estado="salió",
                  ticket=float(m["ticket_base"][g] + LOCAL["precio_postre"] * gg["acepta"]))
        ocupante[mesa] = None
        with limpieza.request() as rq:
            yield rq; t0 = env.now; yield env.timeout(s["limpieza_min"] * 60)
            if registrar: log_limp.append([round(t0), round(env.now), mesa])
        gg["t_limpio"] = env.now
        yield mesas.put(simpy.PriorityItem(0 if mesa < LOCAL["mesas_salon"] else 1, mesa))

    for w in range(cfg.mozos): env.process(ronda(w))
    for g in range(m["n"]): env.process(grupo(g))
    env.run(until=cfg.dur + 4 * 3600)

    # ---------------------------------------------------------------- métricas de la réplica
    at = [x for x in G if x.get("t_salida") is not None and x["estado"] == "salió"]
    fue = [x for x in G if x["estado"] == "se fue"]
    d = np.array([x["d_contacto"] for x in at]) if at else np.array([np.nan])
    acep = np.array([x["acepta"] for x in at], float); tick = np.array([x["ticket"] for x in at])
    via = [x.get("via") for x in at]
    fin_turno = max([x["t_salida"] for x in at] + [cfg.dur])
    out = dict(
        semilla=semilla, sistema=sistema, mozos=cfg.mozos, mesas_atendidas=len(at), se_fueron=len(fue),
        conversion=float(acep.mean()), ticket=float(tick.mean()), ventas=float(tick.sum()),
        contacto_min=float(np.nanmean(d)), contacto_p90_min=float(np.nanpercentile(d, 90)),
        en_ventana=float(np.nanmean(d <= LOCAL["meta_min"][1])),
        via_alerta=via.count("alerta") / max(len(at), 1), via_ronda=via.count("ronda") / max(len(at), 1),
        via_cuenta=via.count("cuenta") / max(len(at), 1),
        utilizacion=float(ocupado.mean() / fin_turno),
        permanencia_min=float(np.mean([x["t_salida"] - x["t_sentado"] for x in at]) / 60) if at else np.nan,
        espera_ingreso_min=float(np.mean([x["t_sentado"] - x["t_llegada"] - 45 for x in at]) / 60) if at else np.nan,
        duracion_h=fin_turno / 3600,
    )
    if sistema == "SRGP":
        fin_rel = m["comer"]; al = m["alerta"]; hay = al >= 0
        out.update(alerta_acierto=float(np.mean(hay & (al >= fin_rel - VENTANA_PRE) & (al <= fin_rel + VENTANA_POST))),
                   alerta_prematura=float(np.mean(hay & (al < fin_rel - VENTANA_PRE))),
                   alerta_omision=float(np.mean(~hay | (al > fin_rel + VENTANA_POST))))
    if devolver_d:
        out["_d"] = d; out["_acepta"] = acep
    if not registrar:
        return out
    grupos = []
    for x in G:
        if x["estado"] == "se fue":
            grupos.append(dict(id=x["id"], mesa=-1, personas=int(m["personas"][x["id"]]), llegada=round(x["t_llegada"]), salida=round(x["t_salida"]), se_fue=1)); continue
        if x.get("t_sentado") is None: continue
        g = x["id"]
        grupos.append(dict(
            id=g, mesa=x["mesa"], mozo=x["mozo"], personas=int(m["personas"][g]), llegada=round(x["t_llegada"]),
            sentado=round(x["t_sentado"]), pedido=round(x.get("t_pedido", -1)), servido=round(x.get("t_servido", -1)),
            fin=round(x.get("t_fin", -1)), alerta=round(x.get("t_alerta", -1)) if x.get("t_alerta") else -1,
            contacto=round(x.get("t_contacto", -1)), via=x.get("via", ""), acepta=int(bool(x.get("acepta"))),
            cuenta=round(x.get("t_cuenta", -1)) if x.get("t_cuenta") else -1, salida=round(x.get("t_salida", -1)),
            limpio=round(x.get("t_limpio", -1)) if x.get("t_limpio") else -1, ticket=round(x.get("ticket", 0), 2),
            d_contacto=round(x.get("d_contacto", -1), 2), se_fue=0))
    log = dict(grupos=grupos, mozos=log_mozo, limpieza=log_limp, cocina=log_cocina, barra=log_barra,
               secciones=sec, n_mozos=cfg.mozos, duracion=cfg.dur)
    return out, log
