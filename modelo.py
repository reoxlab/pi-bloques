"""Simulador event-driven de colisiones elásticas que cuentan los dígitos de π.

Pared en x=0, bloque pequeño de 1 kg en reposo y bloque grande de 100^n kg
llegando a −1 m/s. En cada paso se calcula el instante exacto del siguiente
choque (pequeño-pared o entre bloques), se avanzan las posiciones y se aplican
las fórmulas de colisión perfectamente elástica en 1D. Sin fricción.
Unidades SI: metros, kilogramos, segundos, m/s.
"""

import json
import math
import time

import numpy as np
from numba import njit

# Geometría física (m): anchos de bloque y posiciones iniciales del borde
# izquierdo de cada bloque. El tamaño visual en el vídeo no va a escala de masa.
ANCHO_PEQ = 0.6
ANCHO_GRA = 1.4
X_PEQ_0 = 1.2
X_GRA_0 = 3.2
V_GRA_0 = -1.0  # m/s, hacia la pared


@njit(cache=True)
def simular(masa_gra, masa_peq, x_peq, x_gra, v_peq, v_gra,
            ancho_peq, registrar):
    """Simula hasta que no quedan choques y cuenta los impactos.

    Parámetros: masas (kg), posiciones del borde izquierdo (m), velocidades
    (m/s), ancho del bloque pequeño (m) y si se registran los eventos.
    Devuelve (conteo, tiempo_total_s, v_peq_final, v_gra_final,
    tiempos_evento, x_peq_evento, x_gra_evento, v_peq_evento, v_gra_evento).
    Los arrays de eventos guardan el estado justo tras cada choque; si
    registrar es False van vacíos. El fin llega cuando el pequeño se aleja
    de la pared y ya no alcanza al grande (0 ≤ v_peq ≤ v_gra).
    """
    conteo = 0
    t = 0.0
    capacidad = 4000000 if registrar else 1
    ev_t = np.empty(capacidad, dtype=np.float64)
    ev_xp = np.empty(capacidad, dtype=np.float64)
    ev_xg = np.empty(capacidad, dtype=np.float64)
    ev_vp = np.empty(capacidad, dtype=np.float64)
    ev_vg = np.empty(capacidad, dtype=np.float64)
    while True:
        # dt al choque con la pared (solo si el pequeño va hacia ella).
        dt_pared = -x_peq / v_peq if v_peq < 0.0 else np.inf
        # dt al choque entre bloques (solo si se acercan).
        hueco = x_gra - (x_peq + ancho_peq)
        cierre = v_peq - v_gra
        dt_bloques = hueco / cierre if cierre > 0.0 else np.inf
        if dt_pared == np.inf and dt_bloques == np.inf:
            break
        if dt_pared <= dt_bloques:
            dt = dt_pared
            x_peq += v_peq * dt
            x_gra += v_gra * dt
            x_peq = 0.0  # pegado a la pared, sin deriva numérica
            v_peq = -v_peq
        else:
            dt = dt_bloques
            x_peq += v_peq * dt
            x_gra += v_gra * dt
            # Fórmulas elásticas 1D (conservan momento y energía cinética).
            suma = masa_peq + masa_gra
            v_peq_nueva = ((masa_peq - masa_gra) * v_peq
                           + 2.0 * masa_gra * v_gra) / suma
            v_gra_nueva = ((masa_gra - masa_peq) * v_gra
                           + 2.0 * masa_peq * v_peq) / suma
            v_peq = v_peq_nueva
            v_gra = v_gra_nueva
        t += dt
        conteo += 1
        if registrar:
            i = conteo - 1
            ev_t[i] = t
            ev_xp[i] = x_peq
            ev_xg[i] = x_gra
            ev_vp[i] = v_peq
            ev_vg[i] = v_gra
    if registrar:
        return (conteo, t, v_peq, v_gra, ev_t[:conteo], ev_xp[:conteo],
                ev_xg[:conteo], ev_vp[:conteo], ev_vg[:conteo])
    vacio = np.empty(0, dtype=np.float64)
    return conteo, t, v_peq, v_gra, vacio, vacio, vacio, vacio, vacio


def caso(n, registrar=False):
    """Ejecuta el caso de razón de masas 100^n con las condiciones del vídeo.

    Parámetro: n entero 0…6. Devuelve un dict con conteo, tiempo físico
    total, velocidades finales y, si registrar, los arrays de eventos.
    """
    masa_gra = float(100 ** n)
    salida = simular(masa_gra, 1.0, X_PEQ_0, X_GRA_0, 0.0, V_GRA_0,
                     ANCHO_PEQ, registrar)
    conteo, t_total, v_peq, v_gra = salida[:4]
    datos = {
        "n": n,
        "masa_grande_kg": masa_gra,
        "masa_pequeno_kg": 1.0,
        "conteo": int(conteo),
        "tiempo_fisico_s": float(t_total),
        "v_pequeno_final_m_s": float(v_peq),
        "v_grande_final_m_s": float(v_gra),
    }
    if registrar:
        datos["eventos"] = {
            "t": salida[4], "x_peq": salida[5], "x_gra": salida[6],
            "v_peq": salida[7], "v_gra": salida[8],
        }
    return datos


def muestrear(datos, tiempos):
    """Muestrea el estado real del simulador en tiempos físicos dados.

    Parámetros: dict de caso(registrar=True) y array de tiempos (s) dentro
    de [0, tiempo_fisico_s]. Devuelve (x_peq, x_gra, conteo_acumulado) como
    arrays: posiciones extrapoladas linealmente desde el último evento y
    número exacto de choques ocurridos hasta cada instante.
    """
    ev = datos["eventos"]
    tiempos = np.asarray(tiempos, dtype=np.float64)
    idx = np.searchsorted(ev["t"], tiempos, side="right") - 1
    x_peq = np.empty_like(tiempos)
    x_gra = np.empty_like(tiempos)
    antes = idx < 0
    x_peq[antes] = X_PEQ_0
    x_gra[antes] = X_GRA_0 + V_GRA_0 * tiempos[antes]
    despues = ~antes
    i = idx[despues]
    dt = tiempos[despues] - ev["t"][i]
    x_peq[despues] = ev["x_peq"][i] + ev["v_peq"][i] * dt
    x_gra[despues] = ev["x_gra"][i] + ev["v_gra"][i] * dt
    conteo = (idx + 1).astype(np.int64)
    return x_peq, x_gra, conteo


def energia_cinetica(masa_peq, v_peq, masa_gra, v_gra):
    """Energía cinética total (J) de los dos bloques.

    Parámetros: masas (kg) y velocidades (m/s). Devuelve julios.
    """
    return 0.5 * masa_peq * v_peq ** 2 + 0.5 * masa_gra * v_gra ** 2


def punto_fase(v_peq, v_gra, masa_gra):
    """Punto de fase de velocidades normalizado, sobre el círculo unidad.

    Parámetros: velocidades del bloque pequeño y del grande (m/s) y masa
    del grande (kg; el pequeño es 1 kg). Devuelve (x, y) con
    x = v_peq/sqrt(masa_gra) e y = v_gra: por conservación de la energía
    x² + y² = 1, así que cada choque marca un punto sobre el círculo y
    los impactos contra la pared caen en la mitad derecha y los de entre
    bloques en la izquierda, llenando el círculo del fondo a la cima.
    """
    return v_peq / math.sqrt(masa_gra), v_gra


def main():
    """Corre los 7 casos, mide tiempos y escribe resultados.json.

    Sin parámetros. Devuelve el dict de resultados (también impreso).
    """
    simular(1.0, 1.0, X_PEQ_0, X_GRA_0, 0.0, V_GRA_0, ANCHO_PEQ, False)
    casos = []
    for n in range(7):
        inicio = time.perf_counter()
        datos = caso(n)
        datos["segundos_simulacion"] = time.perf_counter() - inicio
        datos["energia_inicial_j"] = energia_cinetica(
            1.0, 0.0, datos["masa_grande_kg"], V_GRA_0)
        datos["energia_final_j"] = energia_cinetica(
            1.0, datos["v_pequeno_final_m_s"],
            datos["masa_grande_kg"], datos["v_grande_final_m_s"])
        casos.append(datos)
        print(f"n={n} masa={datos['masa_grande_kg']:,.0f} kg "
              f"choques={datos['conteo']:,} "
              f"t_fisico={datos['tiempo_fisico_s']:.4f} s "
              f"sim={datos['segundos_simulacion']:.4f} s")
    resultados = {
        "descripcion": "Colisiones elásticas event-driven; pequeño 1 kg en "
                       "reposo, grande 100^n kg a -1 m/s, pared en x=0.",
        "pi": math.pi,
        "casos": casos,
    }
    with open("resultados.json", "w", encoding="utf-8") as f:
        json.dump(resultados, f, ensure_ascii=False, indent=2)
    return resultados


if __name__ == "__main__":
    main()
