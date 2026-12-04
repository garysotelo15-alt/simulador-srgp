# Simulador SRGP — gemelo digital del salón

Simulación de eventos discretos del servicio en salón del restaurante del caso de estudio, para comparar
el modo actual (el mozo se entera del fin del plato en sus rondas o cuando el cliente pide la cuenta)
con el servicio asistido por el SRGP (alerta del filtro de Kalman al mozo).

Herramientas: **SimPy** (eventos discretos), **SciPy** (distribuciones, calibración y pruebas estadísticas),
**Streamlit** (interfaz y animación).

## Cómo correrlo

1. Instala Python 3.10 o superior.
2. En una terminal, dentro de esta carpeta:

```
pip install -r requirements.txt
streamlit run app.py
```

3. Se abre el navegador en http://localhost:8501. La primera carga tarda unos 20 segundos (calibra y simula 20 turnos).

## Qué hay en cada pestaña

| Pestaña | Qué muestra |
|---|---|
| Gemelo digital del salón | Un turno animado: 50 mesas de salón, 20 de terraza, mozos, cocina, barra, cámaras. Alterna entre «Con SRGP» y «Línea base reactiva»; clic en una mesa para ver su curva de consumo y el filtro de Kalman |
| Motor SimPy + EKF + pruebas SciPy | Indicadores con IC 95 %, prueba pareada (t o Wilcoxon según Shapiro-Wilk), corrección de Holm y tamaño del efecto; validación del simulador |
| Sensibilidad | Mozos (8 a 14), mes de demanda, dificultad de la detección y filtro encendido o apagado |
| Panel del gerente (SPC) | Carta X-barra del tiempo de atención y carta p de la conversión, con límites del modo actual |
| Datos del turno | Registro de eventos de cada mesa y resultados por réplica, descargables en CSV |
| Supuestos y trazabilidad | Origen de cada parámetro (Anexo, Capítulo 5, literatura o supuesto) y calibración |

## Estructura

```
app.py                 interfaz Streamlit
srgp/parametros.py     datos del local (Tablas A2 y A3) y supuestos, con su origen
srgp/deteccion.py      curvas de consumo, lecturas de cámara, filtro de Kalman y regla de meseta (Cap. 5)
srgp/salon.py          modelo SimPy: llegadas, mesas, anfitrionas, cocina, barra, limpieza y mozos como agentes
srgp/estadistica.py    calibración (brentq), comparación pareada, Holm, cartas de control
srgp/animacion.py      prepara un turno para la animación
srgp/animacion.html    gemelo digital (canvas)
```

## Cómo se calibra la conversión

La aceptación del postre es `p_max × receptividad(d)`, con *d* = minutos entre el fin del plato y el contacto.
La receptividad es 1 dentro de 5 minutos y decae después con constante τ.
- τ se resuelve para que el modo actual pierda 20 % de la conversión posible (Voleo, 2024: 15 a 25 %).
- p_max se fija para que el modo actual reproduzca el 31 % real (Tabla A2).

## Límites

Son resultados de simulación. Los tiempos de tarea, la ronda de vigilancia, la paciencia del comensal y la
curva de receptividad son supuestos que deben reemplazarse con el cronometraje del salón en horas punta.
No se mide la venta real: el ticket con SRGP es una proyección.
