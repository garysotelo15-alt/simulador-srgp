# -*- coding: utf-8 -*-
"""
Parametros del modelo. Cada valor indica su origen:
  REAL       = dato del local (Anexo de la tesis, Tablas A2 y A3; gestion comercial 2025)
  PUBLICADO  = literatura citada en la tesis
  VALIDACION = resultado de la validacion de la capa del modelo (Capitulo 5)
  SUPUESTO   = valor razonable sin medir: se reemplaza con el cronometraje del salon
"""

# ---------------------------------------------------------------- Local (REAL, Anexo)
LOCAL = dict(
    nombre="Restaurante del caso de estudio (pollería y parrilla, centro comercial, Lima)",
    mesas_salon=50, mesas_terraza=20,          # Tabla A2: 70 mesas (50 salón + 20 terraza)
    anfitrionas=2, bartenders=3,                # Anexo: 2 anfitrionas, 3 bartenders
    cocina_personal=12,                         # Anexo: 5 horneros + 2 parrilleros + 5 cocineros
    mozos_min=8, mozos_max=14,                  # Tabla A2: dotación de 8 a 14 mozos
    ticket=107.00,                              # Tabla A2: ticket promedio ponderado
    conversion=0.31,                            # Tabla A2: 28,450 postres / 92,083 mesas
    precio_postre=12.90,                        # Anexo: postre de precio único
    mesas_anio=92083, mesas_dia=252,            # Tabla A2
    pico_factor=3.3,                            # Cap. 3: picos de hasta 3.3 veces el flujo base
    meta_min=(3.0, 5.0),                        # Tabla A4: meta de atención post-consumo 3 a 5 min
    reactivo_rango=(8.0, 20.0),                 # Cap. 1: tiempo reactivo observado 8 a 20 min
    perdida_reactiva=(0.15, 0.25),              # Cap. 3 (Voleo, 2024): el modelo reactivo pierde 15-25 % de la conversión
)

# Tabla A3: mesas facturadas por mes, días del mes y ticket promedio
MESES = {
    "Enero": (5811, 31, 106.51), "Febrero": (5310, 28, 106.51), "Marzo": (4762, 31, 106.51),
    "Abril": (4391, 30, 106.51), "Mayo": (8216, 31, 106.50), "Junio": (7148, 30, 106.51),
    "Julio": (13833, 31, 106.50), "Agosto": (7371, 31, 106.51), "Septiembre": (6535, 30, 106.51),
    "Octubre": (7037, 31, 106.50), "Noviembre": (8114, 30, 106.50), "Diciembre": (13555, 31, 112.40),
    "Promedio 2025": (92083, 365, 107.00),
}

# --------------------------------------------- Detección por nivel de dificultad (Cap. 5, Tabla 9)
DETECCION = {
    "Típico (MAPE 0.15, 1 oclusión/min)": dict(mape=0.15, ocl_min=1.0, ocl_dur=4.0, p_esp=0.3, p_sobras=0.20),
    "Borde (MAPE 0.23, 2 oclusiones/min)": dict(mape=0.23, ocl_min=2.0, ocl_dur=5.0, p_esp=0.3, p_sobras=0.25),
    "Extremo (MAPE 0.30, 4 oclusiones/min)": dict(mape=0.30, ocl_min=4.0, ocl_dur=8.0, p_esp=0.4, p_sobras=0.40),
}

# Parámetros del filtro y la regla de estabilidad calibrados en la validación (Cap. 5, sección 5.4)
PAR_EKF = {"theta": 0.8, "r0": 0.0004, "h_alto": 120.0, "h_bajo": 120.0, "q_v": 2e-08}

# ---------------------------------------------------------------- Supuestos de operación (SUPUESTO)
SUPUESTOS = dict(
    fraccion_bloque=0.50,      # el turno pico simulado (4 h) concentra la mitad de las mesas del día
    menu_min=4.0,              # minutos desde que se sienta hasta que pide (exponencial)
    t_pedido_min=2.0,          # tomar el pedido
    cocina_min=12.0,           # preparación del plato principal (lognormal, CV 0.25)
    cocina_cap=20,             # comandas que la cocina prepara a la vez
    t_servir_min=1.0,          # servir los platos
    t_oferta_min=1.0,          # hacer la oferta sugestiva
    t_visita_falsa_min=0.75,   # ir a una mesa que todavía come (alerta prematura)
    barra_min=3.0,             # preparar el postre o café en la barra
    t_postre_min=0.5,          # servir el postre
    comer_postre_min=8.0,      # consumir el postre
    sobremesa_min=5.0,         # después de rechazar la oferta, hasta pedir la cuenta (exponencial)
    paciencia_cuenta_min=12.0, # sin contacto, minutos hasta que el comensal pide la cuenta (lognormal, CV 0.5)
    t_cobro_min=2.0,           # cobrar
    limpieza_min=3.0,          # limpiar y montar la mesa (2 operarios de limpieza, Anexo)
    caminar_s=20.0,            # caminar hasta la mesa
    ronda_s=100.0,             # vigilancia: segundos por mesa ocupada en la ronda (calibrado al rango 8-20 min)
    p_nota=0.60,               # probabilidad de notar en una pasada que la mesa terminó (calibrado)
    paciencia_ingreso_min=15.0,# espera máxima en el ingreso antes de irse (walk-away)
    ticket_cv=0.35,            # variación del consumo base por mesa
    p_ofrece=1.0,              # probabilidad de que el mozo haga la oferta al contactar sin protocolo
)

FUENTES = [
    ("Mesas del local", "70 (50 salón + 20 terraza)", "Tabla A2", "Real"),
    ("Mozos en turno", "8 a 14", "Tabla A2", "Real"),
    ("Anfitrionas / bartenders / cocina", "2 / 3 / 12 personas", "Anexo, descripción de procesos", "Real"),
    ("Mesas por día", "252 en promedio; por mes según Tabla A3", "Tablas A2 y A3", "Real"),
    ("Ticket promedio", "S/ 107.00", "Tabla A2", "Real"),
    ("Conversión de postres", "31 %", "Tabla A2", "Real"),
    ("Precio del postre", "S/ 12.90", "Anexo, carta", "Real"),
    ("Pico de demanda", "hasta 3.3 veces el flujo base", "Capítulo 3", "Real"),
    ("Tiempo reactivo actual", "8 a 20 min", "Capítulo 1 (Hostie AI, 2025)", "Publicado"),
    ("Ventana de receptividad", "3 a 5 min", "Tabla A4; Mohammed et al. (2024)", "Publicado"),
    ("Conversión que pierde el modo reactivo", "15 % a 25 %", "Capítulo 3 (Voleo, 2024)", "Publicado"),
    ("Error del módulo de volumen (MAPE)", "0.15 objetivo; 0.23 estado del arte", "Capítulo 5; Gu y Liu (2025)", "Publicado"),
    ("Filtro de Kalman y regla de meseta", "θ 0.80, espera 120 s", "Capítulo 5, sección 5.4", "Validación"),
    ("Curvas de consumo, pausas, sobras, oclusiones", "ver Tabla 12", "Capítulo 5, sección 5.3", "Supuesto"),
    ("Tiempos de tarea del mozo, cocina, barra, sobremesa", "ver barra lateral", "—", "Supuesto"),
    ("Ronda de vigilancia", "100 s por mesa ocupada; nota la mesa en 60 % de las pasadas", "Calibrado al rango 8-20 min", "Supuesto"),
]
