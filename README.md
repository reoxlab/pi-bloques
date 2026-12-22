# pi-bloques — Dos bloques cuentan π (Reox Lab)

Vídeo vertical de 45 s: un bloque grande empuja a uno pequeño de 1 kg contra
una pared, con choques perfectamente elásticos y sin fricción. Al multiplicar
la masa grande por 100 en cada ronda (100^n kg, n = 0…6), el número total de
choques va escribiendo los dígitos de π.

## Conteos medidos (simulador propio, verificados en tests)

| n | Masa grande | Choques |
|---|---|---|
| 0 | 1 kg | 3 |
| 1 | 100 kg | 31 |
| 2 | 10.000 kg | 314 |
| 3 | 1.000.000 kg | 3.141 |
| 4 | 100.000.000 kg | 31.415 |
| 5 | 10.000.000.000 kg | 314.159 |
| 6 | 1.000.000.000.000 kg | 3.141.592 |

Condiciones: bloque pequeño de 1 kg en reposo, grande llegando a −1 m/s,
pared rígida. El caso extremo (3.141.592 choques) se cuenta en ~0,02 s.

## Cómo funciona

- `modelo.py` — simulador *event-driven* en Python/Numba: en cada paso
  calcula el instante exacto del siguiente choque (pequeño-pared o entre
  bloques), avanza las posiciones y aplica las fórmulas elásticas 1D.
  Nada de pasos de tiempo fijos: cada impacto se cuenta uno a uno.
- `render.py` — dibuja los 1.350 fotogramas (1080×1920, 30 fps) con PIL y
  los codifica con ffmpeg. En los casos lentos el reloj es lineal; en los
  casos con ráfaga de choques el reloj de reproducción es no lineal (avanza
  por fracción de eventos, declarado en pantalla) muestreando estados
  reales del simulador. Dibuja el círculo de fase de velocidades donde
  cada choque marca un punto (pared dorado a la derecha, entre bloques
  rosa a la izquierda), con perturbación visual por golpe (onda, chispas,
  aplastamiento, temblor). Mezcla la banda con un clic por golpe en los
  casos lentos y tren de clics en las ráfagas, y normaliza a −14 LUFS.
- `tests/test_modelo.py` — conteos exactos, conservación de energía,
  estado final y velocidad del caso grande.
- `resultados.json` — conteos, tiempos físicos y velocidades finales.

## Reproducir

```bash
python3 modelo.py            # conteos y resultados.json
python3 -m pytest tests/ -q  # tests
python3 render.py            # vídeo, portada y mosaico (requiere assets/banda.wav)
```

## Créditos

- Simulado con Python/Numba.
- Música instrumental generada localmente (licencia MIT), instrumental, en local.
- Ciencia y tecnología sin humo — @reoxlab.
