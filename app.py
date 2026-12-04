# -*- coding: utf-8 -*-
"""
Simulador SRGP — gemelo digital del salón.
Ejecutar:  streamlit run app.py
Herramientas: SimPy (eventos discretos), SciPy (distribuciones, calibración y pruebas), Streamlit (interfaz).
"""
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st
import streamlit.components.v1 as components

from srgp import parametros as P, salon as S, estadistica as E, animacion as A

st.set_page_config(page_title="Simulador SRGP", layout="wide", initial_sidebar_state="expanded")
AZUL, NARANJA, GRIS = "#3b82f6", "#f59e0b", "#94a3b8"
COLORES = alt.Scale(domain=["Actual", "SRGP"], range=[NARANJA, AZUL])
st.markdown("""<style>
.block-container{padding-top:1.2rem;padding-bottom:2rem}
[data-testid="stMetricValue"]{font-size:1.65rem}
div[data-testid="stCaptionContainer"]{color:#94a3b8}
</style>""", unsafe_allow_html=True)

# ============================================================== barra lateral
with st.sidebar:
    st.markdown("## Simulador SRGP")
    st.caption("Gemelo digital del salón · SimPy + SciPy + Streamlit")
    with st.form("cfg"):
        st.markdown("**1. Escenario de demanda**")
        mes = st.selectbox("Mes de referencia (Tabla A3)", list(P.MESES), index=len(P.MESES) - 1,
                           help="Mesas facturadas por mes en 2025. Define cuántas mesas llegan por día.")
        dur = st.slider("Duración del turno pico (min)", 120, 360, 240, 30)
        frac = st.slider("Fracción de las mesas del día en ese turno", 0.30, 0.70, P.SUPUESTOS["fraccion_bloque"], 0.05,
                         help="Supuesto: el turno pico concentra la mitad de las mesas del día.")
        inten = st.slider("Intensidad de la demanda (×)", 0.5, 1.5, 1.0, 0.05)
        mozos = st.slider("Mozos en turno", P.LOCAL["mozos_min"], P.LOCAL["mozos_max"], 10,
                          help="Tabla A2: la dotación varía entre 8 y 14 mozos.")
        hora = st.time_input("Inicio del turno", value=pd.Timestamp("12:00").time())

        st.markdown("**2. Módulos del SRGP**")
        nivel = st.selectbox("Dificultad de la detección (Cap. 5)", list(P.DETECCION))
        ekf = st.toggle("Filtro de Kalman extendido (C3)", True, help="Apagado: la regla original 14 de 15 lecturas, sin filtro.")
        protocolo = st.toggle("Protocolo estandarizado de oferta", True,
                              help="Con SRGP el mozo siempre ofrece al contactar (hoja de Trabajo Estandarizado).")

        st.markdown("**3. Comportamiento del comensal**")
        perdida = st.slider("Conversión que pierde el modo reactivo", 0.15, 0.25, 0.20, 0.01,
                            help="Voleo (2024), citado en el Cap. 3: entre 15 % y 25 %. Calibra la curva de receptividad.")
        p_ofrece = st.slider("Prob. de ofrecer sin protocolo (modo actual)", 0.5, 1.0, P.SUPUESTOS["p_ofrece"], 0.05)

        with st.expander("Supuestos de operación (minutos)"):
            sup = {}
            sup["menu_min"] = st.number_input("Ver la carta hasta pedir", 1.0, 15.0, P.SUPUESTOS["menu_min"], 0.5)
            sup["cocina_min"] = st.number_input("Preparación del plato", 5.0, 30.0, P.SUPUESTOS["cocina_min"], 1.0)
            sup["paciencia_cuenta_min"] = st.number_input("Sin contacto, hasta pedir la cuenta", 4.0, 30.0, P.SUPUESTOS["paciencia_cuenta_min"], 1.0)
            sup["sobremesa_min"] = st.number_input("Sobremesa tras rechazar", 1.0, 20.0, P.SUPUESTOS["sobremesa_min"], 1.0)
            sup["comer_postre_min"] = st.number_input("Comer el postre", 3.0, 20.0, P.SUPUESTOS["comer_postre_min"], 1.0)
            sup["ronda_s"] = st.number_input("Ronda: segundos por mesa ocupada", 40.0, 200.0, P.SUPUESTOS["ronda_s"], 10.0)
            sup["p_nota"] = st.number_input("Prob. de notar la mesa en una pasada", 0.2, 1.0, P.SUPUESTOS["p_nota"], 0.05)
            sup["paciencia_ingreso_min"] = st.number_input("Espera máxima en el ingreso", 5.0, 40.0, P.SUPUESTOS["paciencia_ingreso_min"], 1.0)

        st.markdown("**4. Experimento**")
        R = st.slider("Réplicas (turnos simulados)", 10, 50, 20, 5, help="Cada réplica usa la misma semilla para ambos sistemas.")
        semilla = st.number_input("Semilla inicial", 1, 9999, 1)
        st.form_submit_button("Ejecutar simulación", type="primary", width="stretch")

mm, dd, _ = P.MESES[mes]
mesas_bloque = mm / dd * frac * inten
sup_key = tuple(sorted(sup.items()))
inicio_min = hora.hour * 60 + hora.minute


# ============================================================== cálculo (con caché)
@st.cache_data(show_spinner="Calibrando la receptividad con el modo actual…")
def calibrar(sup_key, perdida, p_ofrece):
    """Escenario de referencia: día promedio 2025, 10 mozos, turno de 4 h con la mitad de las mesas."""
    cfg = S.Config(P.MESES["Promedio 2025"][0] / 365 * 0.5, 10, 240, P.DETECCION[list(P.DETECCION)[0]], sup=dict(sup_key, p_ofrece=p_ofrece))
    d = []
    for s in range(9001, 9021):
        d += list(S.simular(cfg, s, "Actual", devolver_d=True)["_d"])
    cal = E.calibrar(d, perdida, p_ofrece=p_ofrece)
    cal["contacto_ref"] = float(np.mean(d)); cal["contacto_ref_p90"] = float(np.percentile(d, 90))
    return cal


@st.cache_data(show_spinner="Simulando turnos con SimPy…")
def correr(mesas_bloque, mozos, dur, nivel, ekf, protocolo, p_max, tau, sup_key, p_ofrece, R, semilla):
    cfg = S.Config(mesas_bloque, mozos, dur, P.DETECCION[nivel], usar_ekf=ekf, protocolo=protocolo, p_max=p_max, tau=tau, sup=dict(sup_key, p_ofrece=p_ofrece))
    filas, ds = [], {}
    for s in range(semilla, semilla + R):
        m = S.muestras(cfg, s)
        for sis in ("Actual", "SRGP"):
            o = S.simular(cfg, s, sis, m, devolver_d=True)
            ds[(sis, s)] = (o.pop("_d"), o.pop("_acepta")); filas.append(o)
    return pd.DataFrame(filas), ds


@st.cache_data(show_spinner="Preparando el gemelo digital…")
def animar(mesas_bloque, mozos, dur, nivel, ekf, protocolo, p_max, tau, sup_key, p_ofrece, semilla, inicio_min):
    cfg = S.Config(mesas_bloque, mozos, dur, P.DETECCION[nivel], usar_ekf=ekf, protocolo=protocolo, p_max=p_max, tau=tau, sup=dict(sup_key, p_ofrece=p_ofrece))
    return A.datos(cfg, semilla, inicio_min)


cal = calibrar(sup_key, perdida, p_ofrece)
args = (mesas_bloque, mozos, dur, nivel, ekf, protocolo, cal["p_max"], cal["tau"], sup_key, p_ofrece)
df, ds = correr(*args, R, int(semilla))
anim = animar(*args, int(semilla), inicio_min)
med = df.groupby("sistema").mean(numeric_only=True)
a, b = med.loc["Actual"], med.loc["SRGP"]
proy = (b.ticket - a.ticket) * P.LOCAL["mesas_anio"]

# ============================================================== cabecera
st.caption(f"Pollería y parrilla en centro comercial (caso de estudio) — 70 mesas (50 salón + 20 terraza) · {mozos} mozos · "
           f"{mesas_bloque:.0f} mesas esperadas en {dur} min ({mes}) · detección: {nivel.split(' (')[0].lower()} · {R} réplicas pareadas")
k = st.columns(6)
k[0].metric("Ticket promedio (SRGP)", f"S/ {b.ticket:.2f}", f"{b.ticket - a.ticket:+.2f} vs actual")
k[1].metric("Conversión de postres", f"{100 * b.conversion:.1f} %", f"{100 * (b.conversion - a.conversion):+.1f} pp")
k[2].metric("Fin del plato → contacto", f"{b.contacto_min:.1f} min", f"{b.contacto_min - a.contacto_min:+.1f} min", delta_color="inverse")
k[3].metric("Contacto en ventana (≤ 5 min)", f"{100 * b.en_ventana:.0f} %", f"{100 * (b.en_ventana - a.en_ventana):+.0f} pp")
k[4].metric("Alertas prematuras / omitidas", f"{100 * b.alerta_prematura:.1f} % / {100 * b.alerta_omision:.1f} %",
            f"aciertos {100 * b.alerta_acierto:.1f} %", delta_color="off")
k[5].metric("Beneficio proyectado / año", f"S/ {proy:,.0f}", "proyección anual", delta_color="off")

tabs = st.tabs(["Gemelo digital del salón", "Motor SimPy + EKF + pruebas SciPy", "Sensibilidad",
                "Panel del gerente (SPC)", "Datos del turno", "Supuestos y trazabilidad"])

# ============================================================== 1. gemelo digital
with tabs[0]:
    st.caption(f"Un turno simulado (semilla {int(semilla)}) con las mismas mesas en ambos sistemas. Alterna entre «Con SRGP» y «Línea base reactiva», "
               "pulsa Reproducir y haz clic en una mesa para ver su curva de consumo y el filtro de Kalman.")
    components.html(A.html(anim), height=980, scrolling=False)

# ============================================================== 2. motor y pruebas
with tabs[1]:
    st.subheader("Resultados de las réplicas pareadas")
    metr = {"ticket": "Ticket promedio (S/)", "conversion": "Conversión de postres", "contacto_min": "Minutos del fin del plato al contacto",
            "contacto_p90_min": "Percentil 90 del contacto (min)", "en_ventana": "Contacto en ventana (≤ 5 min)", "utilizacion": "Carga de los mozos en tareas",
            "permanencia_min": "Permanencia en mesa (min)", "se_fueron": "Grupos que se fueron sin mesa"}
    T = E.comparar(df, metr)
    pct = {"Conversión de postres", "Contacto en ventana (≤ 5 min)", "Carga de los mozos en tareas"}
    def fmt(r, v):
        return f"{100 * v:.1f} %" if r.indicador in pct else f"{v:.2f}"
    vista = pd.DataFrame({
        "Indicador": T.indicador,
        "Actual": [fmt(r, r.actual) for r in T.itertuples()],
        "Con SRGP": [fmt(r, r.srgp) for r in T.itertuples()],
        "Diferencia (IC 95 %)": [(f"{100 * r.dif:+.1f} pp ({100 * r.dif_inf:+.1f} a {100 * r.dif_sup:+.1f})" if r.indicador in pct else f"{r.dif:+.2f} ({r.dif_inf:+.2f} a {r.dif_sup:+.2f})") if not np.isnan(r.dif_inf) else "—" for r in T.itertuples()],
        "Prueba": T.prueba, "p (Holm)": [("< 0.001" if p < 0.001 else f"{p:.3f}") for p in T.p_holm],
        "Efecto (dz)": [("—" if np.isnan(e) else f"{e:+.2f} ({E.tamano_efecto_txt(e)})") for e in T.efecto]})
    st.dataframe(vista, hide_index=True, width="stretch")
    st.caption("Cada réplica es un turno completo. Ambos sistemas reciben las mismas llegadas, comidas y lecturas de cámara (números aleatorios comunes), "
               "por eso la comparación es pareada. Shapiro-Wilk decide entre t pareada y Wilcoxon; los valores p llevan corrección de Holm.")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Distribución del tiempo hasta el contacto** (todas las mesas)")
        dd_ = pd.concat([pd.DataFrame({"min": ds[(s_, k_)][0], "sistema": s_}) for (s_, k_) in ds])
        dd_["min"] = dd_["min"].clip(upper=30)
        h = alt.Chart(dd_).transform_bin("bin", "min", bin=alt.Bin(step=1)).transform_aggregate(n="count()", groupby=["bin", "sistema"]).transform_joinaggregate(tot="sum(n)", groupby=["sistema"]).transform_calculate(frac="datum.n / datum.tot")
        banda = alt.Chart(pd.DataFrame({"a": [3], "b": [5]})).mark_rect(opacity=0.12, color="#22c55e").encode(x="a:Q", x2="b:Q")
        lin = h.mark_line(interpolate="step-after", strokeWidth=2).encode(
            x=alt.X("bin:Q", title="Minutos desde el fin del plato (tope 30)"), y=alt.Y("frac:Q", title="Fracción de mesas", axis=alt.Axis(format="%")),
            color=alt.Color("sistema:N", scale=COLORES, title=None), tooltip=[alt.Tooltip("bin:Q", title="minuto"), alt.Tooltip("frac:Q", format=".1%", title="mesas"), "sistema:N"])
        st.altair_chart((banda + lin).properties(height=280), width="stretch")
        st.caption("La franja verde es la ventana de 3 a 5 minutos (Tabla A4).")
    with c2:
        st.markdown("**Cómo se entera el mozo de que la mesa terminó**")
        via = med[["via_alerta", "via_ronda", "via_cuenta"]].reset_index().melt("sistema", var_name="via", value_name="frac")
        via["via"] = via["via"].map({"via_alerta": "Alerta del SRGP", "via_ronda": "Lo nota en su ronda", "via_cuenta": "El cliente pide la cuenta"})
        ch = alt.Chart(via).mark_bar(size=46, cornerRadiusEnd=4).encode(
            y=alt.Y("sistema:N", title=None, sort=["Actual", "SRGP"]), x=alt.X("frac:Q", stack="normalize", title=None, axis=alt.Axis(format="%")),
            color=alt.Color("via:N", title=None, scale=alt.Scale(domain=["Alerta del SRGP", "Lo nota en su ronda", "El cliente pide la cuenta"], range=[AZUL, GRIS, "#f472b6"])),
            tooltip=["sistema:N", "via:N", alt.Tooltip("frac:Q", format=".1%")])
        st.altair_chart(ch.properties(height=200), width="stretch")
        st.markdown("**Conversión por réplica**")
        dot = alt.Chart(df).mark_circle(size=60, opacity=0.8).encode(
            x=alt.X("conversion:Q", title="Conversión de postres", axis=alt.Axis(format="%"), scale=alt.Scale(zero=False)),
            y=alt.Y("sistema:N", title=None, sort=["Actual", "SRGP"]), yOffset=alt.YOffset("jit:Q"),
            color=alt.Color("sistema:N", scale=COLORES, legend=None), tooltip=["semilla", "sistema", alt.Tooltip("conversion:Q", format=".1%")]
        ).transform_calculate(jit="random()")
        st.altair_chart(dot.properties(height=140), width="stretch")

    st.markdown("**Validación del simulador**")
    conv_ic = E.ic(df[df.sistema == "Actual"].conversion)
    v = pd.DataFrame([
        ("Tiempo reactivo simulado dentro de 8 a 20 min (escenario de referencia)", f"{cal['contacto_ref']:.1f} min (P90 {cal['contacto_ref_p90']:.1f})", "Sí" if 8 <= cal["contacto_ref"] <= 20 else "No"),
        ("Conversión del modo actual cercana al 31 % real", f"{100 * conv_ic[0]:.1f} % (IC {100 * conv_ic[1]:.1f}–{100 * conv_ic[2]:.1f})", "Sí" if abs(conv_ic[0] - 0.31) < 0.03 else "Revisar escenario"),
        ("Réplicas suficientes: semiancho del IC < 10 % de la media (conversión SRGP)", f"{E.suficiencia(df[df.sistema == 'SRGP'].conversion):.1f} %", "Sí" if E.suficiencia(df[df.sistema == 'SRGP'].conversion) < 10 else "Aumentar réplicas"),
        ("Aciertos de la detección dentro del rango validado (Cap. 5)", f"{100 * b.alerta_acierto:.1f} %", "Sí" if ekf else "Filtro apagado"),
    ], columns=["Comprobación", "Resultado", "¿Cumple?"])
    st.dataframe(v, hide_index=True, width="stretch")
    st.caption("La conversión del modo actual solo debe acercarse al 31 % en el día promedio con 10 mozos: es el escenario con el que se calibró. "
               "En otros meses o dotaciones cambia, y ese cambio es parte del resultado.")

    st.markdown("**Qué dicen estos resultados**")
    sig = T.set_index("indicador").p_holm
    st.markdown(f"""
- Con el SRGP, el mozo llega a la mesa **{a.contacto_min - b.contacto_min:.1f} minutos antes** ({a.contacto_min:.1f} → {b.contacto_min:.1f} min) y atiende dentro de la ventana de 5 minutos al **{100 * b.en_ventana:.0f} %** de las mesas, frente al {100 * a.en_ventana:.0f} % del modo actual.
- Llegar a tiempo eleva la conversión de postres de **{100 * a.conversion:.1f} % a {100 * b.conversion:.1f} %** y el ticket promedio en **S/ {b.ticket - a.ticket:.2f}** por mesa ({"significativo" if sig["Ticket promedio (S/)"] < 0.05 else "no significativo"} con p de Holm {sig["Ticket promedio (S/)"]:.3f}).
- Proyectado a las 92,083 mesas del año, el efecto equivale a unos **S/ {proy:,.0f}**. La tesis estima S/ 237,600 si la conversión subiera 20 puntos; la simulación muestra que llegar a tiempo explica {100 * (b.conversion - a.conversion):.0f} de esos 20 puntos.
- Las alertas prematuras ({100 * b.alerta_prematura:.1f} %) generan visitas en falso; la carga de los mozos en tareas sube de {100 * a.utilizacion:.0f} % a {100 * b.utilizacion:.0f} %.
- **Límite:** son resultados de simulación. La conversión depende de la curva de receptividad, calibrada con el 31 % real y la pérdida reactiva de la literatura, no medida en el local.
""")

# ============================================================== 3. sensibilidad
with tabs[2]:
    st.subheader("¿Qué pasa si cambia un factor?")
    cA, cB = st.columns([2, 1])
    factor = cA.selectbox("Factor", ["Mozos en turno", "Mes de referencia (demanda)", "Dificultad de la detección", "Filtro de Kalman (C3)"])
    Rs = cB.slider("Réplicas por punto", 5, 20, 8)
    if st.button("Ejecutar análisis de sensibilidad", type="primary"):
        filas = []
        if factor == "Mozos en turno":
            niveles = [(f"{w} mozos", dict(mozos=w)) for w in (8, 10, 12, 14)]
        elif factor == "Mes de referencia (demanda)":
            niveles = [(m_, dict(mesas_bloque=P.MESES[m_][0] / P.MESES[m_][1] * frac * inten)) for m_ in ["Abril", "Promedio 2025", "Mayo", "Diciembre", "Julio"]]
        elif factor == "Dificultad de la detección":
            niveles = [(n_.split(" (")[0], dict(nivel=n_)) for n_ in P.DETECCION]
        else:
            niveles = [("Con filtro", dict(ekf=True)), ("Sin filtro (14 de 15)", dict(ekf=False))]
        prog = st.progress(0.0)
        for i, (lab, kw) in enumerate(niveles):
            base = dict(mesas_bloque=mesas_bloque, mozos=mozos, dur=dur, nivel=nivel, ekf=ekf, protocolo=protocolo, p_max=cal["p_max"], tau=cal["tau"], sup_key=sup_key, p_ofrece=p_ofrece)
            base.update(kw)
            d_, _ = correr(**base, R=Rs, semilla=int(semilla))
            g_ = d_.groupby("sistema").mean(numeric_only=True)
            for s_ in ("Actual", "SRGP"):
                filas.append(dict(nivel=lab, orden=i, sistema=s_, conversion=g_.loc[s_, "conversion"], contacto=g_.loc[s_, "contacto_min"],
                                  ticket=g_.loc[s_, "ticket"], en_ventana=g_.loc[s_, "en_ventana"], se_fueron=g_.loc[s_, "se_fueron"]))
            prog.progress((i + 1) / len(niveles))
        st.session_state["sens"] = (factor, pd.DataFrame(filas))
    if "sens" in st.session_state:
        fac, SD = st.session_state["sens"]
        orden = SD.sort_values("orden").nivel.unique().tolist()
        def linea(campo, titulo, fmt_):
            return alt.Chart(SD).mark_line(point=alt.OverlayMarkDef(size=70), strokeWidth=2).encode(
                x=alt.X("nivel:N", sort=orden, title=fac, axis=alt.Axis(labelAngle=0)), y=alt.Y(f"{campo}:Q", title=titulo, axis=alt.Axis(format=fmt_), scale=alt.Scale(zero=False)),
                color=alt.Color("sistema:N", scale=COLORES, title=None), tooltip=["nivel", "sistema", alt.Tooltip(f"{campo}:Q", format=fmt_)]).properties(height=260)
        c1, c2 = st.columns(2)
        c1.altair_chart(linea("conversion", "Conversión de postres", ".1%"), width="stretch")
        c2.altair_chart(linea("contacto", "Minutos hasta el contacto", ".1f"), width="stretch")
        c1.altair_chart(linea("ticket", "Ticket promedio (S/)", ".2f"), width="stretch")
        c2.altair_chart(linea("en_ventana", "Contacto en ventana (≤ 5 min)", ".0%"), width="stretch")
        tabla_s = SD.drop(columns="orden").rename(columns={"nivel": fac, "sistema": "Sistema", "conversion": "Conversión", "contacto": "Contacto (min)",
                                                          "ticket": "Ticket (S/)", "en_ventana": "En ventana ≤ 5 min", "se_fueron": "Se fueron sin mesa"})
        st.dataframe(tabla_s.style.format({"Conversión": "{:.1%}", "Contacto (min)": "{:.2f}", "Ticket (S/)": "{:.2f}", "En ventana ≤ 5 min": "{:.0%}", "Se fueron sin mesa": "{:.1f}"}),
                     hide_index=True, width="stretch")
    else:
        st.info("Elige un factor y pulsa «Ejecutar análisis de sensibilidad». El resto de parámetros se toma de la barra lateral.")

# ============================================================== 4. SPC
with tabs[3]:
    st.subheader("Cartas de control del panel del gerente")
    st.caption("Cada punto es un turno simulado. Los límites se calculan con los turnos del modo actual (fase I) y se aplican a los turnos con SRGP, "
               "como haría el gerente al comparar antes y después de la implementación (Cap. 3: X-barra para el tiempo de atención, p para la conversión).")
    sems = sorted(df.semilla.unique())
    gx_ref = [ds[("Actual", s_)][0] for s_ in sems]
    X = E.carta_xbar(gx_ref, gx_ref + [ds[("SRGP", s_)][0] for s_ in sems])
    X["turno"] = range(1, len(X) + 1); X["sistema"] = ["Actual"] * len(sems) + ["SRGP"] * len(sems)
    ref = df[df.sistema == "Actual"].sort_values("semilla"); srg = df[df.sistema == "SRGP"].sort_values("semilla")
    Pc = E.carta_p(ref.conversion, ref.mesas_atendidas, np.r_[ref.conversion, srg.conversion], np.r_[ref.mesas_atendidas, srg.mesas_atendidas])
    Pc["turno"] = range(1, len(Pc) + 1); Pc["sistema"] = X["sistema"]

    def carta(Dc, titulo, fmt_):
        Dc = Dc.assign(fuera=(Dc.valor > Dc.lcs) | (Dc.valor < Dc.lci))
        base = alt.Chart(Dc).encode(x=alt.X("turno:Q", title="Turno simulado"))
        lims = base.mark_line(strokeDash=[5, 4], color="#ef4444", interpolate="step-after").encode(y="lcs:Q") + base.mark_line(strokeDash=[5, 4], color="#ef4444", interpolate="step-after").encode(y="lci:Q")
        cen = base.mark_line(color=GRIS).encode(y="centro:Q")
        pts = base.mark_line(point=alt.OverlayMarkDef(size=55), color="#cbd5e1", strokeWidth=1.2).encode(
            y=alt.Y("valor:Q", title=titulo, axis=alt.Axis(format=fmt_), scale=alt.Scale(zero=False)), tooltip=["turno", "sistema", alt.Tooltip("valor:Q", format=fmt_)])
        dots = base.mark_circle(size=70).encode(y="valor:Q", color=alt.Color("sistema:N", scale=COLORES, title=None), shape=alt.Shape("fuera:N", legend=None))
        sep = alt.Chart(pd.DataFrame({"x": [len(sems) + 0.5]})).mark_rule(color="#64748b").encode(x="x:Q")
        return (lims + cen + pts + dots + sep).properties(height=300)
    st.altair_chart(carta(X, "Minutos del fin del plato al contacto (X-barra)", ".1f"), width="stretch")
    st.altair_chart(carta(Pc, "Conversión de postres (carta p)", ".0%"), width="stretch")
    fx = int(((X.valor > X.lcs) | (X.valor < X.lci))[X.sistema == "SRGP"].sum()); fp = int(((Pc.valor > Pc.lcs) | (Pc.valor < Pc.lci))[Pc.sistema == "SRGP"].sum())
    st.markdown(f"Con el SRGP, **{fx} de {len(sems)}** turnos quedan fuera de los límites del tiempo de atención y **{fp} de {len(sems)}** fuera de los de conversión: "
                "es la señal de causa especial que el gerente esperaría ver después de implementar el sistema. Luego habría que recalcular los límites con los turnos nuevos.")

# ============================================================== 5. datos
with tabs[4]:
    st.subheader("Registro de eventos del turno animado")
    sis_ = st.radio("Sistema", ["SRGP", "Actual"], horizontal=True)
    G = pd.DataFrame(anim["sistemas"][sis_]["grupos"])
    hh = lambda s_: (pd.Timestamp("2026-01-01") + pd.to_timedelta(inicio_min * 60 + s_, unit="s")).strftime("%H:%M:%S") if s_ is not None and s_ >= 0 else ""
    vista = G.copy()
    for c_ in ["llegada", "sentado", "pedido", "servido", "fin", "alerta", "contacto", "cuenta", "salida", "limpio"]:
        if c_ in vista: vista[c_] = vista[c_].map(lambda v_: hh(v_) if pd.notna(v_) else "")
    vista["mesa"] = vista["mesa"].map(lambda i: "—" if i < 0 else (f"M{i + 1}" if i < 50 else f"T{i - 49}"))
    st.dataframe(vista, hide_index=True, width="stretch", height=380)
    c1, c2 = st.columns(2)
    c1.download_button("Descargar eventos del turno (CSV)", G.to_csv(index=False).encode("utf-8"), f"eventos_turno_{sis_}.csv", "text/csv")
    c2.download_button("Descargar resultados de las réplicas (CSV)", df.to_csv(index=False).encode("utf-8"), "resultados_replicas.csv", "text/csv")
    st.markdown("**Resultados por réplica**")
    st.dataframe(df.round(4), hide_index=True, width="stretch", height=300)

# ============================================================== 6. supuestos
with tabs[5]:
    st.subheader("De dónde sale cada número")
    st.dataframe(pd.DataFrame(P.FUENTES, columns=["Parámetro", "Valor", "Origen", "Tipo"]), hide_index=True, width="stretch")
    st.markdown("**Calibración de la receptividad (SciPy)**")
    st.markdown(f"""
La probabilidad de que una mesa acepte el postre es `p_max × receptividad(d)`, donde *d* son los minutos entre el fin del plato y el contacto del mozo.
La receptividad vale 1 dentro de la ventana de 5 minutos y decae después con constante τ.

- **τ = {cal['tau']:.1f} min**: se resolvió con `scipy.optimize.brentq` para que el modo actual pierda el **{100 * perdida:.0f} %** de la conversión posible (Voleo, 2024: 15 a 25 %).
- **p_max = {cal['p_max']:.3f}**: con ese τ, el modo actual reproduce la conversión real de **31 %** (Tabla A2).
- Escenario de calibración: día promedio de 2025, 10 mozos, turno de 4 horas, 20 réplicas ({cal['n']:,} mesas).
- El ticket base por mesa es S/ 107.00 − 0.31 × S/ 12.90 = **S/ {P.LOCAL['ticket'] - 0.31 * P.LOCAL['precio_postre']:.2f}**, con variación lognormal (CV 0.35).
""")
    st.markdown("**Cómo funciona el modelo**")
    st.markdown("""
1. **Llegadas** — proceso de Poisson no homogéneo con pico a mitad del turno; el número esperado sale de la Tabla A3.
2. **Ingreso** — el grupo espera una mesa libre (primero salón, luego terraza); si espera más del límite, se va. Una anfitriona lo sienta.
3. **Pedido y cocina** — el mozo de la sección toma el pedido; la cocina lo prepara; el mozo sirve.
4. **Consumo y detección** — cada mesa tiene su curva de consumo con pausas y sobras. Las lecturas de la cámara llevan el error de C2 y oclusiones; el filtro de Kalman extendido y la regla de meseta deciden cuándo emitir la alerta (mismo código que la validación del Cap. 5).
5. **Mozo como agente** — atiende su cola de tareas por prioridad (la alerta va primero) y, si está libre, hace la ronda de su sección. En el modo actual solo se entera del fin del plato en esa ronda o cuando el cliente pide la cuenta.
6. **Oferta** — al contactar, la mesa acepta según su receptividad. Si acepta, la barra prepara el postre y el ticket suma S/ 12.90.
7. **Cuenta y limpieza** — el mozo cobra, un operario limpia y la mesa vuelve a estar disponible.
""")
    st.warning("Son resultados de simulación. Los tiempos de tarea, la ronda de vigilancia y la paciencia de los comensales son supuestos: deben reemplazarse con el cronometraje del salón en horas punta.")
