# SPEC — pi-bloques v1.0.0

- 1080×1920, 30 fps, 45,0 s exactos. Español, SI, coma decimal, miles con punto.
- Marca Reox Lab: carbón #131315, vino #80001E, dorado #CCA757, Montserrat,
  logo v2 en cabecera desde el fotograma 0, pastilla «Simulado con
  Python/Numba», tarjeta de suscripción solo 42–45 s.
- Estructura: 0–3 s gancho (caso extremo contando, pregunta con promesa);
  3–20 s casos n=0…3, dígitos de π encendiéndose; 20–24 s fragmento de
  código sobre el caso n=4; 26–32 s n=5; 32–40 s n=6; 40–42 s veredicto
  (3.141.592 choques); 42–45 s tarjeta final.
- Honestidad: reloj no lineal declarado en pantalla en los casos con
  ráfaga; contador y posiciones salen de estados reales del simulador
  event-driven. Conteos verificados en tests: 3, 31, 314, 3.141, 31.415,
  314.159, 3.141.592.
- Audio: banda instrumental ACE-Step 1.5 (MIT) generada en local, 45 s,
  mezcla a −14 LUFS con clics sintetizados en los casos lentos.
- Publicación prevista: domingo 17 de enero de 2027, 19:00 CST, tras visto
  bueno de Francisco. Sin crons ni redes hasta aprobar.
