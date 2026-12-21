"""Tests del simulador de bloques que cuentan π."""

import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import modelo  # noqa: E402

ESPERADOS = [3, 31, 314, 3141, 31415, 314159, 3141592]


@pytest.mark.parametrize("n,esperado", list(enumerate(ESPERADOS)))
def test_conteo_es_digitos_de_pi(n, esperado):
    """Cada razón 100^n da el conteo que escribe dígitos de π."""
    assert modelo.caso(n)["conteo"] == esperado


def test_energia_conservada():
    """La energía cinética final iguala la inicial en todos los casos."""
    for n in range(7):
        datos = modelo.caso(n)
        e_ini = modelo.energia_cinetica(1.0, 0.0, datos["masa_grande_kg"], -1.0)
        e_fin = modelo.energia_cinetica(
            1.0, datos["v_pequeno_final_m_s"],
            datos["masa_grande_kg"], datos["v_grande_final_m_s"])
        assert e_fin == pytest.approx(e_ini, rel=1e-9)


def test_estado_final_se_aleja():
    """Al terminar, el pequeño no va a la pared ni alcanza al grande."""
    for n in range(7):
        datos = modelo.caso(n)
        assert datos["v_pequeno_final_m_s"] >= 0.0
        assert datos["v_pequeno_final_m_s"] <= datos["v_grande_final_m_s"] + 1e-12


def test_muestreo_coherente():
    """El muestreo da conteos monótonos y el total al final del caso n=2."""
    datos = modelo.caso(2, registrar=True)
    tiempos = np.linspace(0.0, datos["tiempo_fisico_s"], 500)
    x_peq, x_gra, conteo = modelo.muestrear(datos, tiempos)
    assert np.all(np.diff(conteo) >= 0)
    assert conteo[-1] == 314
    assert np.all(x_peq >= -1e-9)
    assert np.all(x_gra >= x_peq + modelo.ANCHO_PEQ - 1e-9)


def test_puntos_de_fase_sobre_el_circulo():
    """Cada choque marca un punto del círculo unidad de velocidades."""
    for n in (0, 1, 2, 3):
        datos = modelo.caso(n, registrar=True)
        ev = datos["eventos"]
        x, y = modelo.punto_fase(ev["v_peq"], ev["v_gra"],
                                 datos["masa_grande_kg"])
        assert np.allclose(x ** 2 + y ** 2, 1.0, atol=1e-9)
        # Pared (x_peq = 0) cae a la derecha; entre bloques, a la izquierda
        # (salvo el último impacto, que ya deja al pequeño alejándose).
        pared = ev["x_peq"] == 0.0
        assert np.all(x[pared] >= 0.0)
        assert np.all(x[~pared][:-1] <= 0.0)


def test_caso_grande_rapido():
    """El caso n=6 (3.141.592 choques) se cuenta en menos de 5 s."""
    modelo.caso(0)  # calienta la compilación de Numba
    inicio = time.perf_counter()
    assert modelo.caso(6)["conteo"] == 3141592
    assert time.perf_counter() - inicio < 5.0
