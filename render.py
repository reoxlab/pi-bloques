"""Renderiza pi-bloques v1.1.0: 1080×1920, 30 fps, 45,0 s exactos.

Dibuja con PIL fotograma a fotograma y los pasa por tubería a ffmpeg.
Las posiciones y el contador salen del simulador event-driven (modelo.py):
en los casos lentos el reloj de reproducción es lineal; en los casos con
ráfaga de choques se usa un reloj no lineal que avanza por fracción de
eventos (declarado en pantalla), muestreando estados reales del simulador.
v1.1.0 (corrección de Francisco): círculo de fase de velocidades donde cada
choque marca un punto (pared a la derecha, entre bloques a la izquierda),
perturbación visual por golpe (onda, chispas, aplastamiento y temblor) y
clic sonoro por golpe en los casos lentos y tren de clics sincronizado con
la ráfaga en los rápidos. El audio mezcla assets/banda.wav (ACE-Step,
−14 LUFS) con esos clics. Sin banda, deja el vídeo mudo y avisa.
"""

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import modelo

W, H, FPS, DUR = 1080, 1920, 30, 45.0
CARBON = (19, 19, 21)
VINO = (128, 0, 30)
VINO_CLARO = (168, 24, 52)
DORADO = (204, 167, 87)
DORADO_CLARO = (240, 205, 130)
BLANCO = (245, 240, 232)
GRIS = (150, 148, 152)
GRIS_OSCURO = (74, 72, 78)
ROSA = (255, 120, 150)
FUENTE = str(Path.home() / ".fonts" / "Montserrat-Variable.ttf")
FUENTE_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
ESC = 335.0            # px por metro en la escena
SUELO_Y = 1500
PARED_X = 112           # borde derecho de la pared en pantalla (con cámara 0)
DIGITOS = "3,141592"

# Segmentos: (inicio, fin, n, título, subtítulo, modo)
# modo: "lineal" reloj físico lineal; "eventos" reloj por fracción de choques;
# "gancho" como eventos pero solo la primera parte del caso extremo.
SEGMENTOS = [
    (0.0, 3.0, 6, "¿Dos bloques cuentan π?",
     "quédate: el conteo final es π", "gancho"),
    (3.0, 7.0, 0, "1 kg contra 1 kg",
     "choques elásticos, sin fricción", "lineal"),
    (7.0, 11.0, 1, "Masa ×100",
     "100 kg contra 1 kg", "lineal"),
    (11.0, 15.5, 2, "Masa ×100 otra vez",
     "reloj no lineal: conteo a ritmo constante", "eventos"),
    (15.5, 20.0, 3, "Cada ×100 añade un dígito…",
     "¿aguanta hasta el final?", "eventos"),
    (20.0, 26.0, 4, "El simulador, por dentro",
     "reloj no lineal: conteo a ritmo constante", "eventos"),
    (26.0, 32.0, 5, "Casi π completo",
     "reloj no lineal: conteo a ritmo constante", "eventos"),
    (32.0, 40.0, 6, "El caso extremo",
     "miles de choques por fotograma", "eventos"),
    (40.0, 42.0, 6, "Los choques escriben π",
     "3.141.592 impactos, contados uno a uno", "veredicto"),
]
CODIGO = [
    "dt = min(dt_pared, dt_bloques)",
    "x_peq += v_peq * dt  # avance exacto",
    "v_peq, v_gra = choque_elastico(...)",
    "conteo += 1  # cada impacto suma",
]

_cache_fuentes = {}


def fuente(tam, peso="Bold"):
    """Devuelve la Montserrat variable en el tamaño y peso pedidos.

    Parámetros: tamaño en px y nombre de peso (Regular, SemiBold, Bold,
    ExtraBold, Black). Devuelve un ImageFont cacheado.
    """
    clave = (tam, peso)
    if clave not in _cache_fuentes:
        f = ImageFont.truetype(FUENTE, tam)
        try:
            f.set_variation_by_name(peso)
        except Exception:
            pass
        _cache_fuentes[clave] = f
    return _cache_fuentes[clave]


def fuente_mono(tam):
    """Devuelve DejaVu Sans Mono en el tamaño pedido (solo para código).

    Parámetro: tamaño en px. Devuelve un ImageFont cacheado.
    """
    clave = ("mono", tam)
    if clave not in _cache_fuentes:
        _cache_fuentes[clave] = ImageFont.truetype(FUENTE_MONO, tam)
    return _cache_fuentes[clave]


def fmt(n):
    """Formatea un entero con punto de miles, estilo español.

    Parámetro: entero. Devuelve texto como «3.141.592».
    """
    return f"{int(n):,}".replace(",", ".")


def ancho_texto(draw, texto, f, tracking=0):
    """Mide el ancho real de un texto con su fuente y tracking opcional.

    Parámetros: ImageDraw, texto, fuente y px extra entre letras.
    Devuelve el ancho en px.
    """
    caja = draw.textbbox((0, 0), texto, font=f)
    return (caja[2] - caja[0]) + tracking * max(0, len(texto) - 1)


def texto_centrado(draw, cx, y, texto, f, color, tracking=0):
    """Dibuja texto centrado en cx con la parte superior en y.

    Parámetros: draw, centro x, y superior, texto, fuente, color y tracking.
    Devuelve el ancho dibujado.
    """
    w = ancho_texto(draw, texto, f, tracking)
    x = cx - w / 2
    if tracking == 0:
        draw.text((x, y), texto, font=f, fill=color)
    else:
        for ch in texto:
            draw.text((x, y), ch, font=f, fill=color)
            x += ancho_texto(draw, ch, f) + tracking
    return w


def ajustar_fuente(draw, texto, tam_max, ancho_max, peso="ExtraBold"):
    """Busca el mayor tamaño ≤ tam_max cuyo texto cabe en ancho_max.

    Parámetros: draw, texto, tamaño máximo, ancho máximo y peso.
    Devuelve la fuente elegida.
    """
    tam = tam_max
    while tam > 20 and ancho_texto(draw, texto, fuente(tam, peso)) > ancho_max:
        tam -= 4
    return fuente(tam, peso)


def fondo_base():
    """Crea el fondo fijo: degradado carbón/vino, rejilla y cabecera.

    Sin parámetros. Devuelve la imagen RGB base que se copia por fotograma.
    """
    im = Image.new("RGB", (W, H), CARBON)
    px = np.zeros((H, W, 3), dtype=np.float64)
    yy = np.linspace(0, 1, H)[:, None]
    xx = np.linspace(0, 1, W)[None, :]
    brillo = 1.0 - 0.55 * ((xx - 0.5) ** 2 + (yy - 0.42) ** 2) * 2.2
    for c in range(3):
        px[:, :, c] = CARBON[c] * brillo + VINO[c] * 0.16 * (1 - yy)
    im = Image.fromarray(np.clip(px, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im, "RGBA")
    for x in range(0, W, 90):
        d.line([(x, 210), (x, SUELO_Y)], fill=(255, 255, 255, 14), width=1)
    for y in range(240, SUELO_Y, 90):
        d.line([(0, y), (W, y)], fill=(255, 255, 255, 14), width=1)
    # Cabecera: logo v2 + REOX LAB + pastilla de herramienta.
    logo = Image.open("assets/logo-v2.png").convert("RGB").resize(
        (104, 104), Image.Resampling.LANCZOS)
    mascara = Image.new("L", (104, 104), 0)
    ImageDraw.Draw(mascara).rounded_rectangle([0, 0, 103, 103], 22, fill=255)
    im.paste(logo, (40, 30), mascara)
    d = ImageDraw.Draw(im, "RGBA")
    d.rounded_rectangle([40, 30, 143, 133], 22, outline=DORADO + (200,), width=2)
    d.text((168, 44), "REOX LAB", font=fuente(56, "ExtraBold"),
           fill=BLANCO)
    texto_pastilla = "Simulado con Python/Numba"
    f = fuente(31, "SemiBold")
    w = ancho_texto(d, texto_pastilla, f)
    x0 = W - 40 - w - 36
    d.rounded_rectangle([x0, 150, W - 40, 202], 26,
                        fill=VINO + (235,), outline=DORADO + (255,), width=2)
    d.text((x0 + 18, 159), texto_pastilla, font=f, fill=DORADO_CLARO)
    d.line([(40, 216), (W - 40, 216)], fill=DORADO + (120,), width=2)
    return im


def estado_eventos(datos, s):
    """Estado real del simulador en la coordenada continua de eventos s.

    Parámetros: dict de caso(registrar=True) y s entre 0 y el conteo total.
    Devuelve (x_peq, x_gra, conteo): interpola linealmente entre el evento
    floor(s) y el siguiente, que es la trayectoria exacta entre choques.
    Antes del primer evento interpola desde las condiciones iniciales.
    """
    ev = datos["eventos"]
    total = datos["conteo"]
    s = min(max(s, 0.0), float(total))
    i = int(math.floor(s))
    if i >= total:
        return float(ev["x_peq"][-1]), float(ev["x_gra"][-1]), total
    frac = s - i
    if i == 0:
        t0, xp0, xg0, vp, vg = 0.0, modelo.X_PEQ_0, modelo.X_GRA_0, 0.0, modelo.V_GRA_0
    else:
        t0 = float(ev["t"][i - 1])
        xp0, xg0 = float(ev["x_peq"][i - 1]), float(ev["x_gra"][i - 1])
        vp, vg = float(ev["v_peq"][i - 1]), float(ev["v_gra"][i - 1])
    dt = (float(ev["t"][i]) - t0) * frac
    return xp0 + vp * dt, xg0 + vg * dt, i


def estados_segmento(datos, seg):
    """Calcula el estado de cada fotograma de un segmento.

    Parámetros: datos del caso con eventos y tupla del segmento.
    Devuelve lista de (t_video, x_peq, x_gra, conteo, progreso) donde
    progreso 0…1 marca el avance del caso (1 = conteo completo).
    """
    inicio, fin, n, _tit, _sub, modo = seg
    n_frames = int(round((fin - inicio) * FPS))
    estados = []
    for k in range(n_frames):
        t = inicio + k / FPS
        u = k / max(1, n_frames - 1)
        if modo == "veredicto":
            x_peq, x_gra, conteo = estado_eventos(datos, datos["conteo"])
            estados.append((t, x_peq, x_gra, conteo, 1.0))
        elif modo == "gancho":
            p = 0.42 * (u ** 1.25)  # solo la primera parte del caso extremo
            x_peq, x_gra, conteo = estado_eventos(datos, p * datos["conteo"])
            estados.append((t, x_peq, x_gra, conteo, p))
        elif modo == "lineal":
            p = min(1.0, u / 0.88)
            t_fis = p * datos["tiempo_fisico_s"]
            xp, xg, c = modelo.muestrear(datos, np.array([t_fis]))
            estados.append((t, float(xp[0]), float(xg[0]), int(c[0]), p))
        else:  # eventos
            p = min(1.0, u / 0.88)
            # Arranque suave para ver la aproximación y cierre con respiro.
            p_suave = p * p * (3 - 2 * p) if p < 0.12 else p
            x_peq, x_gra, conteo = estado_eventos(
                datos, p_suave * datos["conteo"])
            estados.append((t, x_peq, x_gra, conteo, p))
    return estados


def camaras(estados, escalas=None):
    """Suaviza la posición de cámara (m) para seguir la acción sin saltos.

    Parámetro: lista de estados del segmento. Devuelve array de offsets de
    cámara en metros, limitado para que la pared entre en cuadro al chocar.
    """
    objetivos = []
    for i, (_t, xp, xg, _c, _p) in enumerate(estados):
        esc = escalas[i] if escalas is not None else ESC
        vista = (W - PARED_X) / esc  # metros visibles tras la pared
        if xg + modelo.ANCHO_GRA <= vista:
            cam = 0.0  # todo cabe: pared y bloques en cuadro
        else:
            centro = (min(xp, 0.9) + xg + modelo.ANCHO_GRA) / 2
            cam = min(max(centro - vista / 2, 0.0), 2.4)
        if xg + modelo.ANCHO_GRA - cam > vista:
            cam = xg + modelo.ANCHO_GRA - vista
        if xp < 1.0:
            cam = min(cam, xp + 0.05)  # el bloque pequeño nunca sale de cuadro
        objetivos.append(max(cam, 0.0))
    cam = np.array(objetivos, dtype=np.float64)
    for _ in range(3):  # media móvil repetida = suavizado fuerte
        cam = np.convolve(np.pad(cam, 12, mode="edge"),
                          np.ones(25) / 25, mode="valid")
    for i, (_t, xp, _xg, _c, _p) in enumerate(estados):
        if xp < 1.0:
            cam[i] = min(cam[i], xp + 0.05)
    return np.maximum(cam, 0.0)


def dibujar_escena(im, xp, xg, cam, n, destello, fantasmas, esc=ESC,
                   tipo="bloque", t_video=0.0):
    """Dibuja pared, pista y bloques enormes sobre la imagen.

    Parámetros: imagen, posiciones físicas (m), offset de cámara (m),
    exponente de masa n, intensidad de perturbación 0…1 (decae tras cada
    golpe), posiciones fantasma del bloque pequeño, escala px/m, tipo del
    último golpe («pared» o «bloque») y tiempo de vídeo para el temblor.
    La perturbación aplasta el bloque pequeño, sacude pared y bloque
    grande y lanza onda y chispas desde el punto de contacto, para que
    cada impacto se vea aunque los bloques apenas se desplacen.
    Devuelve la imagen modificada.
    """
    temblor = destello * 5.0 * math.sin(t_video * 110.0)
    d = ImageDraw.Draw(im, "RGBA")
    # Pista y suelo.
    d.rectangle([0, SUELO_Y, W, SUELO_Y + 14], fill=DORADO + (255,))
    d.rectangle([0, SUELO_Y + 14, W, H], fill=(22, 18, 22, 255))
    for x in range(-40, W + 40, 80):
        d.line([(x, SUELO_Y + 90), (x + 44, SUELO_Y + 14)],
               fill=(255, 255, 255, 26), width=5)
    # Pared con franjas doradas (se mueve con la cámara).
    pared_der = PARED_X - cam * esc + (temblor if tipo == "pared" else 0.0)
    d.rectangle([pared_der - 80, 1080, pared_der, SUELO_Y],
                fill=(52, 48, 54, 255), outline=DORADO + (255,), width=3)
    for y in range(1100, SUELO_Y - 40, 92):
        d.polygon([(pared_der - 76, y + 44), (pared_der - 4, y),
                   (pared_der - 4, y + 30), (pared_der - 76, y + 74)],
                  fill=DORADO + (150,))
    def a_px(x_m):
        """Convierte metros físicos a px de pantalla con la cámara actual."""
        return PARED_X + (x_m - cam) * esc
    lado_peq = modelo.ANCHO_PEQ * esc
    lado_gra = modelo.ANCHO_GRA * esc
    # Fantasmas del bloque pequeño (desenfoque de la vibración real).
    for gx in fantasmas:
        x0 = a_px(gx)
        d.rounded_rectangle([x0, SUELO_Y - lado_peq, x0 + lado_peq, SUELO_Y],
                            18, fill=DORADO + (78,))
    # Bloque grande vino con borde dorado y masa rotulada.
    xg0 = a_px(xg) + (temblor if tipo == "bloque" else 0.0)
    d.ellipse([xg0 + 14, SUELO_Y - 16, xg0 + lado_gra - 14, SUELO_Y + 22],
              fill=(0, 0, 0, 130))
    d.rounded_rectangle([xg0, SUELO_Y - lado_gra, xg0 + lado_gra, SUELO_Y],
                        26, fill=VINO + (255,), outline=DORADO + (255,),
                        width=6)
    d.rounded_rectangle([xg0 + 22, SUELO_Y - lado_gra + 22,
                         xg0 + lado_gra - 22, SUELO_Y - 22],
                        18, outline=DORADO_CLARO + (90,), width=2)
    if n == 0:
        etiqueta = "1 kg"
        f = fuente(64, "ExtraBold")
        texto_centrado(d, xg0 + lado_gra / 2, SUELO_Y - lado_gra / 2 - 40,
                       etiqueta, f, BLANCO)
    else:
        f = fuente(76, "ExtraBold")
        base = "100"
        w_base = ancho_texto(d, base, f)
        f_sup = fuente(46, "ExtraBold")
        sup = str(n)
        w_sup = ancho_texto(d, sup, f_sup)
        f_kg = fuente(52, "SemiBold")
        w_kg = ancho_texto(d, " kg", f_kg)
        x = xg0 + lado_gra / 2 - (w_base + w_sup + w_kg) / 2
        y = SUELO_Y - lado_gra / 2 - 48
        d.text((x, y), base, font=f, fill=BLANCO)
        d.text((x + w_base, y - 6), sup, font=f_sup, fill=DORADO_CLARO)
        d.text((x + w_base + w_sup, y + 18), " kg", font=f_kg, fill=BLANCO)
    # Bloque pequeño dorado, aplastado un instante por cada golpe.
    aplasta = 1.0 - 0.13 * destello
    estira = 1.0 + 0.07 * destello
    ancho_peq_px = lado_peq * aplasta
    alto_peq_px = lado_peq * estira
    xp0 = a_px(xp) + (lado_peq - ancho_peq_px) / 2
    d.ellipse([xp0 + 8, SUELO_Y - 12, xp0 + ancho_peq_px - 8, SUELO_Y + 18],
              fill=(0, 0, 0, 130))
    d.rounded_rectangle([xp0, SUELO_Y - alto_peq_px,
                         xp0 + ancho_peq_px, SUELO_Y],
                        18, fill=DORADO + (255,), outline=DORADO_CLARO + (255,),
                        width=5)
    texto_centrado(d, xp0 + ancho_peq_px / 2, SUELO_Y - alto_peq_px / 2 - 32,
                   "1 kg", fuente(48, "ExtraBold"), (60, 42, 8))
    # Perturbación de impacto: onda expansiva y chispas en el contacto.
    if destello > 0.03:
        cy = SUELO_Y - alto_peq_px / 2
        contactos = [xp0 if tipo == "pared" else xp0 + ancho_peq_px]
        if destello > 0.85:  # ráfaga: golpea por los dos lados a la vez
            contactos = [xp0, xp0 + ancho_peq_px]
        for cx in contactos:
            for anillo in range(3):
                r = 26 + (1.0 - destello) * 150 + anillo * 34
                alfa = int(210 * destello * (1.0 - anillo * 0.3))
                d.ellipse([cx - r, cy - r, cx + r, cy + r],
                          outline=DORADO_CLARO + (max(alfa, 0),), width=5)
            for k in range(10):
                ang = k * 2.39996 + t_video * 7.0  # ángulo áureo, sin patrón
                largo = (36 + 70 * destello) * (0.6 + 0.4 * math.sin(k * 12.9))
                d.line([(cx, cy),
                        (cx + largo * math.cos(ang),
                         cy + largo * math.sin(ang))],
                       fill=(255, 240, 190, int(200 * destello)), width=4)
            d.ellipse([cx - 24, cy - 24, cx + 24, cy + 24],
                      fill=(255, 244, 200, int(230 * destello)))
    return im


def dibujar_cabecera_texto(im, seg, conteo, digitos_vivos, pulso, progreso=0.0):
    """Dibuja título, contador gigante y franja de dígitos de π.

    Parámetros: imagen, segmento, conteo actual, cuántos dígitos de π van
    encendidos y pulso 0…1 para el dígito recién ganado.
    Devuelve la imagen modificada.
    """
    _ini, _fin, _n, titulo, subtitulo, _modo = seg
    d = ImageDraw.Draw(im, "RGBA")
    f_tit = ajustar_fuente(d, titulo, 72, W - 110)
    texto_centrado(d, W / 2, 238, titulo, f_tit, BLANCO)
    f_sub = ajustar_fuente(d, subtitulo, 40, W - 130, peso="SemiBold")
    texto_centrado(d, W / 2, 330, subtitulo, f_sub, DORADO_CLARO)
    texto_centrado(d, W / 2, 404, "CHOQUES", fuente(38, "SemiBold"),
                   GRIS, tracking=14)
    texto_conteo = fmt(conteo)
    f_cont = ajustar_fuente(d, texto_conteo, 196, W - 90, peso="Black")
    texto_centrado(d, W / 2, 452, texto_conteo, f_cont, DORADO_CLARO)
    # Franja π = 3,141592 con dígitos que se encienden.
    f_pi = fuente(76, "ExtraBold")
    prefijo = "π = "
    w_total = ancho_texto(d, prefijo, f_pi) + sum(
        ancho_texto(d, ch, f_pi) for ch in DIGITOS)
    x = W / 2 - w_total / 2
    d.text((x, 682), prefijo, font=f_pi, fill=GRIS)
    x += ancho_texto(d, prefijo, f_pi)
    for i, ch in enumerate(DIGITOS):
        vivo = i < digitos_vivos
        es_nuevo = vivo and i == digitos_vivos - 1 and pulso > 0
        f = fuente(int(76 + 26 * pulso), "ExtraBold") if es_nuevo else f_pi
        color = DORADO_CLARO if vivo else (112, 109, 118)
        d.text((x, 682 - (13 * pulso if es_nuevo else 0)), ch,
               font=f, fill=color)
        x += ancho_texto(d, ch, f_pi)
    d.rounded_rectangle([240, 786, W - 240, 798], 6, fill=GRIS_OSCURO + (160,))
    if progreso > 0:
        d.rounded_rectangle([240, 786, 240 + (W - 480) * min(1.0, progreso), 798],
                            6, fill=DORADO + (255,))
    return im


def dibujar_circulo_fase(im, datos, conteo, energia):
    """Dibuja el círculo de fase donde cada golpe marca un punto.

    Parámetros: imagen, datos del caso con eventos, choques ya ocurridos
    y perturbación 0…1 para el halo del punto actual. El punto de fase
    (v_peq/sqrt(masa_grande), v_grande) vive sobre el círculo unidad por
    conservación de la energía: los golpes contra la pared caen en la
    mitad derecha (dorado) y los de entre bloques en la izquierda (rosa),
    llenando el círculo desde el fondo hasta la cima. Con miles de
    choques se dibuja una muestra uniforme de puntos (el contador sigue
    siendo el conteo exacto). Devuelve la imagen modificada.
    """
    cx, cy, r = W / 2, 988, 118
    capa = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(capa)
    # Disco translúcido y círculo unidad con ejes.
    d.ellipse([cx - r - 26, cy - r - 26, cx + r + 26, cy + r + 26],
              fill=(10, 10, 14, 205), outline=DORADO + (160,), width=2)
    d.line([(cx - r, cy), (cx + r, cy)], fill=(255, 255, 255, 60), width=2)
    d.line([(cx, cy - r), (cx, cy + r)], fill=(255, 255, 255, 60), width=2)
    d.ellipse([cx - r, cy - r, cx + r, cy + r],
              outline=BLANCO + (190,), width=3)
    texto = "cada golpe marca el círculo · dorado pared · rosa bloque"
    f = ajustar_fuente(d, texto, 34, W - 120, peso="SemiBold")
    texto_centrado(d, cx, 806, texto, f, DORADO_CLARO)
    ev = datos["eventos"]
    if conteo > 0:
        paso = max(1, conteo // 720)
        idx = np.arange(0, conteo, paso)
        if idx[-1] != conteo - 1:
            idx = np.append(idx, conteo - 1)
        xs, ys = modelo.punto_fase(ev["v_peq"][idx], ev["v_gra"][idx],
                                   datos["masa_grande_kg"])
        puntos = [(cx + float(x) * r, cy - float(y) * r)
                  for x, y in zip(xs, ys)]
        if 1 < conteo <= 400:  # cuerdas entre golpes consecutivos
            d.line(puntos, fill=(255, 255, 255, 70), width=2)
        radio = 7 if conteo <= 40 else (5 if conteo <= 400 else 4)
        for (px, py), i in zip(puntos, idx):
            color = DORADO_CLARO if ev["x_peq"][i] == 0.0 else ROSA
            d.ellipse([px - radio, py - radio, px + radio, py + radio],
                      fill=color + (235,))
        x_act, y_act = modelo.punto_fase(
            float(ev["v_peq"][conteo - 1]), float(ev["v_gra"][conteo - 1]),
            datos["masa_grande_kg"])
    else:
        x_act, y_act = 0.0, -1.0  # arranque: fondo del círculo
    px, py = cx + x_act * r, cy - y_act * r
    if energia > 0.03:  # halo que late con cada golpe
        halo = 16 + 30 * energia
        d.ellipse([px - halo, py - halo, px + halo, py + halo],
                  outline=(255, 244, 200, int(220 * energia)), width=4)
    d.ellipse([px - 11, py - 11, px + 11, py + 11],
              fill=(255, 255, 255, 255), outline=DORADO + (255,), width=3)
    im.paste(Image.alpha_composite(im.convert("RGBA"), capa).convert("RGB"),
             (0, 0))
    return im


def dibujar_codigo(im):
    """Dibuja el fragmento de código fijo sobre la escena (20–24 s).

    Parámetro: imagen. Devuelve la imagen con el panel de código.
    """
    panel = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(panel)
    d.rounded_rectangle([90, 1140, W - 40, 1420], 28,
                        fill=(10, 10, 14, 228), outline=DORADO + (255,),
                        width=3)
    d.text((126, 1166), "modelo.py · siguiente choque",
           font=fuente(34, "SemiBold"), fill=DORADO_CLARO)
    f = fuente_mono(38)
    for i, linea in enumerate(CODIGO):
        d.text((126, 1226 + i * 46), linea, font=f, fill=BLANCO)
    im.paste(Image.alpha_composite(im.convert("RGBA"), panel).convert("RGB"),
             (0, 0))
    return im


def tarjeta_final(base):
    """Crea la tarjeta de suscripción de los últimos 3 s.

    Parámetro: imagen base (solo para el tamaño). Devuelve la tarjeta vino
    con logo, «¡Suscríbete!», lema y @reoxlab.
    """
    im = Image.new("RGB", (W, H), VINO)
    px = np.zeros((H, W, 3), dtype=np.float64)
    yy = np.linspace(0, 1, H)[:, None]
    for c in range(3):
        px[:, :, c] = VINO[c] * (1.12 - 0.35 * yy) + CARBON[c] * 0.25 * yy
    im = Image.fromarray(np.clip(px, 0, 255).astype(np.uint8))
    logo = Image.open("assets/logo-v2.png").convert("RGB").resize(
        (430, 430), Image.Resampling.LANCZOS)
    mascara = Image.new("L", (430, 430), 0)
    ImageDraw.Draw(mascara).rounded_rectangle([0, 0, 429, 429], 72, fill=255)
    im.paste(logo, (W // 2 - 215, 360), mascara)
    d = ImageDraw.Draw(im, "RGBA")
    d.rounded_rectangle([W // 2 - 215, 360, W // 2 + 214, 789], 72,
                        outline=DORADO + (255,), width=4)
    texto_centrado(d, W / 2, 880, "REOX LAB", fuente(64, "ExtraBold"),
                   BLANCO, tracking=10)
    texto_centrado(d, W / 2, 1030, "¡Suscríbete!",
                   fuente(118, "Black"), DORADO_CLARO)
    texto_centrado(d, W / 2, 1196, "Ciencia y tecnología sin humo",
                   ajustar_fuente(d, "Ciencia y tecnología sin humo", 54,
                                  W - 120, peso="SemiBold"), BLANCO)
    texto_centrado(d, W / 2, 1300, "@reoxlab",
                   fuente(72, "ExtraBold"), DORADO_CLARO)
    texto_centrado(d, W / 2, 1460, "comenta π si lo viste venir",
                   fuente(40, "SemiBold"), (240, 214, 190))
    return im


def generar_fotogramas():
    """Genera los 1350 fotogramas y la lista de clics de golpe.

    Sin parámetros. Devuelve (lista de imágenes PIL, lista de clics como
    tuplas (tiempo_s, amplitud, frecuencia_hz, duración_s)): un clic por
    golpe exacto en los casos lentos y un tren de clics por fotograma con
    choques nuevos en las ráfagas, sincronizado con la perturbación
    visual y con el punto que salta en el círculo de fase.
    """
    base = fondo_base()
    tarjeta = tarjeta_final(base)
    casos = {n: modelo.caso(n, registrar=True) for n in range(7)}
    fotogramas = []
    clics = []
    digitos_por_n = {0: 1, 1: 3, 2: 4, 3: 5, 4: 6, 5: 7, 6: 8}
    for seg in SEGMENTOS:
        inicio, fin, n, _t, _s, modo = seg
        datos = casos[n]
        estados = estados_segmento(datos, seg)
        escalas = []
        for (_t, _xp, _xg, _c, progreso) in estados:
            if modo == "veredicto":
                escalas.append(255.0)
            elif n == 6 and modo == "eventos" and progreso > 0.92:
                f = (progreso - 0.92) / 0.08
                escalas.append(ESC + (255.0 - ESC) * f)
            elif modo == "lineal":
                escalas.append(310.0)  # casos lentos: acción completa visible
            else:
                escalas.append(ESC)
        cams = camaras(estados, escalas)
        if modo == "lineal":
            for t_ev, x_ev in zip(datos["eventos"]["t"],
                                  datos["eventos"]["x_peq"]):
                t_clic = (inicio + (t_ev / datos["tiempo_fisico_s"])
                          * 0.88 * (fin - inicio))
                # Pared suena más grave que el golpe entre bloques.
                frec = 1450.0 if x_ev == 0.0 else 2150.0
                clics.append((t_clic, 0.55, frec, 0.055))
        conteo_prev = None
        energia = 0.0
        for k, (t, xp, xg, conteo, progreso) in enumerate(estados):
            im = base.copy()
            # Perturbación: salta con cada golpe y decae en ~5 fotogramas.
            nuevos = 0 if conteo_prev is None else conteo - conteo_prev
            if nuevos > 0:
                energia = min(1.0, 0.62 + math.log10(nuevos + 1) / 4.0)
                if modo in ("eventos", "gancho"):
                    # Tren de clics de la ráfaga: uno por fotograma con
                    # choques, más agudo según crece el caso.
                    amp = min(0.34, 0.17 + 0.05 * math.log10(nuevos + 1))
                    clics.append((t, amp, 1650.0 + 170.0 * n
                                  + 450.0 * progreso, 0.022))
            else:
                energia *= 0.78
            conteo_prev = conteo
            destello = energia
            tipo = "bloque"
            if conteo > 0 and datos["eventos"]["x_peq"][conteo - 1] == 0.0:
                tipo = "pared"
            # Fantasmas: submuestreo del bloque pequeño dentro del fotograma.
            fantasmas = []
            if modo in ("eventos", "gancho") and 0.02 < progreso < 0.99:
                for frac in (0.25, 0.5, 0.75):
                    s_sub = (progreso + frac * (0.88 / max(1, len(estados))))
                    gx, _gg, _gc = estado_eventos(
                        datos, min(1.0, s_sub) * datos["conteo"])
                    fantasmas.append(gx)
            dibujar_escena(im, xp, xg, float(cams[k]), n, destello, fantasmas,
                           escalas[k], tipo=tipo, t_video=t)
            if modo == "gancho":
                digitos_vivos, pulso = 0, 0.0
            elif modo == "veredicto":
                digitos_vivos, pulso = 8, 0.0
            else:
                antes = digitos_por_n[n - 1] if n > 0 else 0
                if progreso >= 1.0:
                    digitos_vivos = digitos_por_n[n]
                    t_completo = inicio + 0.88 * (fin - inicio)
                    pulso = max(0.0, 1.0 - (t - t_completo) / 0.45)
                else:
                    digitos_vivos, pulso = antes, 0.0
            dibujar_cabecera_texto(im, seg, conteo, digitos_vivos, pulso, progreso)
            im = dibujar_circulo_fase(im, datos, conteo, energia)
            if 20.0 <= t < 24.0:
                im = dibujar_codigo(im)
            # Destello dorado breve al entrar cada caso.
            if t - inicio < 0.14 and inicio > 0:
                velo = Image.new("RGB", (W, H), DORADO_CLARO)
                im = Image.blend(im, velo, 0.35 * (1 - (t - inicio) / 0.14))
            fotogramas.append(im)
    for k in range(int(3.0 * FPS)):
        fotogramas.append(tarjeta.copy())
    assert len(fotogramas) == int(DUR * FPS), len(fotogramas)
    return fotogramas, clics


def escribir_clics(clics, ruta="clics.wav"):
    """Sintetiza los clics de golpe en un WAV estéreo de 45 s.

    Parámetros: lista de tuplas (tiempo_s, amplitud, frecuencia_hz,
    duración_s) y ruta de salida. Devuelve la ruta escrita (48 kHz).
    Cada clic es un pulso senoidal con un poco de ruido y caída rápida:
    en los casos lentos suena cada golpe real; en las ráfagas, un tren
    de clics cortos sigue el ritmo de choques sin saturar.
    """
    sr = 48000
    audio = np.zeros(int(DUR * sr), dtype=np.float64)
    rng = np.random.default_rng(3141592)
    cache = {}
    for t, amp, frec, dur in clics:
        clave = (round(frec), dur)
        if clave not in cache:
            n_muestras = int(dur * sr)
            tt = np.arange(n_muestras) / sr
            envolvente = np.exp(-tt * (160 if dur > 0.03 else 260))
            cache[clave] = (np.sin(2 * np.pi * frec * tt) * 0.75
                            + rng.standard_normal(n_muestras) * 0.30) \
                * envolvente
        clic = cache[clave]
        i0 = int(t * sr)
        fin = min(len(audio), i0 + len(clic))
        if 0 <= i0 < len(audio):
            audio[i0:fin] += clic[:fin - i0] * amp
    estereo = np.stack([audio, audio], axis=1)
    pcm = np.clip(estereo * 32767, -32768, 32767).astype(np.int16)
    import wave
    with wave.open(ruta, "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes(pcm.tobytes())
    return ruta


def codificar(fotogramas, ruta_video="video-sin-audio.mp4"):
    """Codifica los fotogramas a H.264 por tubería hacia ffmpeg.

    Parámetros: lista de imágenes y ruta de salida. Devuelve la ruta.
    """
    cmd = ["ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
           "-crf", "18", "-preset", "medium", "-movflags", "+faststart",
           ruta_video]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)
    for im in fotogramas:
        proc.stdin.write(im.tobytes())
    proc.stdin.close()
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError("ffmpeg falló codificando el vídeo")
    return ruta_video


def medir_lufs(ruta):
    """Mide la sonoridad integrada (LUFS) de un audio con ffmpeg loudnorm.

    Parámetro: ruta del audio. Devuelve el dict de medición de loudnorm.
    """
    cmd = ["ffmpeg", "-i", ruta, "-af",
           "loudnorm=I=-14:TP=-1:LRA=11:print_format=json",
           "-f", "null", "-"]
    salida = subprocess.run(cmd, capture_output=True, text=True).stderr
    inicio = salida.rfind("{")
    return json.loads(salida[inicio:salida.rfind("}") + 1])


def mezclar(ruta_video, ruta_clics, ruta_final="pi-bloques-9x16-v110.mp4"):
    """Mezcla banda ACE-Step (−14 LUFS) y clics con el vídeo.

    Parámetros: vídeo mudo, WAV de clics y ruta final. Devuelve la ruta
    final, o None si falta assets/banda.wav.
    """
    banda = Path("assets/banda.wav")
    if not banda.exists():
        print("AVISO: falta assets/banda.wav; vídeo queda mudo por ahora")
        return None
    # Primera pasada: banda + clics a WAV; segunda: loudnorm lineal medido
    # sobre la mezcla para clavar −14 LUFS y pico ≤ −1 dBTP.
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(banda), "-i", ruta_clics,
         "-filter_complex",
         "[1:a]volume=0.70[clics];[0:a][clics]amix=inputs=2:"
         "duration=first:normalize=0,atrim=0:45,asetpts=N/SR/TB[audio]",
         "-map", "[audio]", "-c:a", "pcm_f32le", "mezcla.wav"],
        check=True, capture_output=True)
    medida = medir_lufs("mezcla.wav")
    print(f"mezcla cruda: {medida['input_i']} LUFS, "
          f"pico {medida['input_tp']} dBTP")
    # Ganancia hasta −14 LUFS con limitador a 192 kHz (true-peak): el
    # loudnorm lineal dejaba el pico por encima de 0 dBTP al codificar AAC.
    ganancia = -14.0 - float(medida["input_i"]) + 0.45
    filtro = (f"volume={ganancia:.2f}dB,aresample=192000,"
              "alimiter=limit=0.68:attack=1:release=30:level=false,"
              "aresample=48000,atrim=0:45,asetpts=N/SR/TB")
    cmd = ["ffmpeg", "-y", "-i", ruta_video, "-i", "mezcla.wav",
           "-map", "0:v", "-map", "1:a", "-af", filtro,
           "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
           "-t", "45", ruta_final]
    subprocess.run(cmd, check=True, capture_output=True)
    return ruta_final


def mosaico(fotogramas, ruta="mosaico.png"):
    """Arma la rejilla de fotogramas de control visual.

    Parámetros: fotogramas y ruta de salida. Devuelve la ruta.
    """
    tiempos = [0.5, 2.0, 5.0, 9.0, 13.0, 18.0, 22.0, 27.0, 30.0, 35.0,
               39.0, 41.0, 43.5]
    cols, filas = 5, 3
    mini_w, mini_h = 324, 576
    lienzo = Image.new("RGB", (cols * mini_w, filas * mini_h), CARBON)
    for i, t in enumerate(tiempos):
        im = fotogramas[min(len(fotogramas) - 1, int(t * FPS))]
        lienzo.paste(im.resize((mini_w, mini_h), Image.Resampling.LANCZOS),
                     ((i % cols) * mini_w, (i // cols) * mini_h))
    lienzo.save(ruta)
    return ruta


def main():
    """Renderiza todo: fotogramas, portada, mosaico, clics y mezcla final.

    Sin parámetros. Devuelve 0 si el MP4 final quedó con audio, 2 si falta
    la banda (el vídeo mudo queda en video-sin-audio.mp4).
    """
    fotogramas, clics = generar_fotogramas()
    print(f"{len(fotogramas)} fotogramas, {len(clics)} clics")
    fotogramas[int(30.0 * FPS)].save("pi-bloques-portada.png")
    mosaico(fotogramas)
    ruta_clics = escribir_clics(clics)
    ruta_video = codificar(fotogramas)
    final = mezclar(ruta_video, ruta_clics)
    if final:
        print("final:", final)
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
