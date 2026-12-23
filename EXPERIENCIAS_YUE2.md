# Experiencias con YuE2

Lo medido y lo que el dueño corrigió, para no repetir errores. Fecha y fuente en cada punto. Agrega aquí lo nuevo.

## Cómo genera YuE2

- Dos etapas. La etapa 1 (modelo autorregresivo) recibe `[Tags] estilo`, `[Lyrics] letra` y el ABC, y produce tokens
  de códec a 25 por segundo en **un solo flujo: voz y banda juntas**. La etapa 2 convierte esos tokens en audio; cada
  cuadro atiende a todo el prefijo y a todos los tokens.
- Orden del prefijo (`comfy/text_encoders/yue2.py`): `[EOD]` instrucciones, `[Tags]` estilo, `[Lyrics]` letra completa,
  `[ABC_START]` ABC completo `[ABC_END]`, `[MUSIC_START]` y los tokens. Las secciones congeladas llevan el mismo prefijo
  completo; el ABC fija cuántos cuadros dura cada sección, y un token congelado solo se reusa si su duración coincide.
  Como el modelo es causal, instrucciones y estilo dan el mismo K/V siempre que su texto no cambie; letra y ABC vienen
  después y cambian todo lo que sigue.
- La etapa 1 es autorregresiva (decide notas, voz y banda de izquierda a derecha). La etapa 2 (KSampler) es difusión
  sobre toda la canción a la vez: no avanza en el tiempo, los primeros pasos fijan lo grueso y los últimos el detalle.
- Misma semilla y mismas entradas reproducen los tokens exactos. Con la misma semilla y otro estilo, solo 1 de cada
  125 tokens coincide: **el estilo no cambia solo la voz**, cambia toda la canción (2026-11-07).
- Las palabras cantadas viven en los tokens: cambiar la letra del prompt con los mismos tokens no cambia lo que se
  canta. Editar letra exige volver a muestrear esa sección (2026-10-01).
- El contexto decae: 34 % de diferencia 1 s después de una sección editada, 5 % a los 20 s (2026-10-01).
- Las voces extra y armonías son generaciones aparte: se desfasan segundos respecto a la principal (0.8 s al inicio,
  3.5 s después). El Studio las alinea por tono contra el ABC; la precisión todavía falla (2026-10-22).

## Voces

- El ABC `c` suena a 277 Hz (C#4), `C` a 140 Hz, `c'` a 554 Hz.
- Primera sección sin historia: en `C` sale hombre aunque se pida mujer; en `c` decide el texto del estilo.
- **La historia amarra al cantante:** la voz de lo ya generado sigue en las secciones siguientes aunque el estilo pida
  otra. Insistir con palabras casi no cambia nada.
- El texto `duet, ...` hace que YuE alterne mujer y hombre por sección, siempre empezando por mujer. Así salieron las
  dos voces de la toma 24 de "El amor no es lo tuyo". Las voces de Nadie te pregunto nacieron con esa línea en el
  estilo: quitarla cambia la voz (2026-11-07).
- Mover la melodía de octava para conseguir un cantante cambia su timbre: el dueño no lo acepta como solución para
  conservar una voz (2026-10-24). Se usó a propósito para la invitada Yue Ri en los duetos de Amoriv.
- "Mover la melodía cambia no solo el género sino el cantante" (dueño, 2026-11-09). Desde ese día elegir el cantante
  de una sección ya no mueve su melodía; es un botón aparte.
- A qué aplica el negativo (`section_generation.py`, 2026-11-09): es el negativo del CFG al muestrear los tokens
  (etapa 1). Con `negative_style` o `section_negative_styles` es el prompt completo (mismas instrucciones, letra y ABC)
  con solo `[Tags]` cambiado, así que el CFG empuja nada más por la diferencia de estilo. Sin texto negativo es
  instrucciones más ABC, sin estilo ni letra. Con CFG 1 no hace nada. No toca la etapa 2.
- Pendiente (dueño, 2026-11-09): el donante de K/V debe salir de los tokens congelados de la canción concepto, y
  falta probarlo con 3 canciones distintas del mismo estilo y cantantes. `kvswap.py` solo ha cambiado canales entre
  renders de la misma canción, alineados cuadro a cuadro.
- Mismos tokens con otros tokens antes de ellos en la etapa 2: la voz cambia, pero casi siempre a dueto (oído del dueño,
  2026-11-07). Cambiar solo el texto del estilo en la etapa 2 no cambia la voz.
- Ningún detector sirve para decidir la voz (2026-11-07): un clasificador MFCC propio marca duetos como hombre;
  Discogs-EffNet encuentra a los hombres pero da muchos falsos; Gemini Flash adivinó por el orden de los archivos.
- Clasificadores contra las etiquetas del dueño (2026-11-08, `scratch/exp_voz/voice_cls.py`; ventanas de 3 s de la voz
  separada; El y Ella de la toma 24, más los renders "desde cero solo El" y "solo Ella"). Probados: el codificador de
  voz de chatterbox (`ve.safetensors`), el encoder de Whisper small, MFCC más tono, y solo el tono (F0).
  - Dejando fuera una sección de la toma 24, separan bien a El de Ella: Whisper 0.95, chatterbox 0.90, MFCC más tono
    0.83.
  - Entrenados en la toma 24 no reconocen al El de otro render: solo marcan como El el 23-60 % del render solo El.
  - Las ventanas de los renders solo El y solo Ella quedan igual de lejos de El y de Ella de la toma 24: cada render
    forma su propio grupo, y lo que separa un render de otro pesa más que quién canta.
  - El tono solo no sirve (0.18): el registro lo pone el ABC, no el cantante.
- Error de diseño a no repetir (2026-11-07): una prueba con una línea inventada, otra semilla y otro orden en cada
  condición no puede decir qué cambió la voz. Usa la canción de prueba y congela todo menos la voz.

### Toma 24 de "El amor no es lo tuyo" sin LoRA, una variable por prueba (2026-11-08, oído del dueño)
- La toma 24 se hizo sin LoRA. Con los mismos valores y sin caché, los tokens divergen a los 2.3 s, pero suena muy
  parecida: el resultado es casi determinista aunque los tokens no.
- Con los tokens congelados, cambiar el texto de la etapa 2 (solo El, solo Ella) no cambia la voz.
- Desde cero, sin `duet` y con todo el estilo nombrando solo a El: sale solo El. Con solo Ella: sale Ella, salvo
  1:01-1:10 (estribillo), que salió masculino.
- CFG 1.0: voz masculina clara y banda más rockera y sucia. CFG 3.0: voz e instrumental más claros, pero "muy metódico".
- **Negativo del CFG con el mismo estilo y la voz opuesta** (`negative_style`, campo "Negative style (CFG)" del Studio):
  la voz más clara obtenida hasta ahora. Con negativo distinto, la melodía no sale idéntica entre las versiones de El y
  de Ella.
- Conditioning de la etapa 2 por capa: con el mismo prefijo, llevar las filas de los tokens de otro render a la toma 24
  cambia el audio **solo en la capa 10, parte V, head 1** (128 valores por cuadro). Banda y voz se mueven juntas ahí:
  ningún corte de capa, K/V o head las separó. Las capas 0-9 y 11-27 casi no cambian el audio. Al oído, las capas
  0-13 de El sobre la toma 24 dieron voz masculina con "feeling" femenino donde antes cantaba Ella.
- Ese canal (capa 10, V, head 1) decide quién canta y la banda: Ella + ese canal de la toma 24 suena idéntica a la
  toma 24, dueto incluido. El "feeling" vive repartido en las otras capas (la 16 lo cambia junto con la melodía).
- Toma 24 intacta y solo ese canal cambiado en las secciones de la otra voz (`scratch/exp_voz/kvswap.py`, `spans`):
  sale solo Ella o solo El, **sin cortes**, con la instrumentación apenas cambiada. Pero suena a "ella intentando
  cantar como él" y al revés: el feeling sigue siendo el de la voz original de esa sección.
- El feeling del cantante está sobre todo en la **capa 16**, y algo en la 19 y la 13 (K y V, los 8 heads). Sumar las
  capas 13, 16 y 19 del donante en esos mismos tramos se oye ligeramente mejor y el feeling del cantante es notorio en
  las dos direcciones (dueño, prueba a ciegas). Lo demás queda igual a la toma 24 (0.97-1.00), sin cortes. La banda de
  los tramos cambiados se acerca a la del donante (0.01-0.08 más lejos de la toma 24 que solo con la capa 10). Las
  capas 0-9, 11-12, 14-15, 17-18 y 20-27 no aportan.
- **Positivo sin ninguna descripción de género y un negativo por sección con la voz contraria**
  (`section_negative_styles`, campo "Section negative style"): casi la toma 24, con el feeling correcto y la
  instrumentación ligeramente distinta. Fallos: desde 1:50 la voz queda rara, y el Bridge 2 cantado
  (1:40-1:51, «Con la cortina entreabierta»; 1:31-1:40 es instrumental), que canta El, salió femenina aunque su negativo pedía a Ella (también con el Interlude 2 pidiendo a El).
- Lo mismo con el LoRA de la toma 24 a 0.6: la canción sale prácticamente idéntica a la toma 24, pero todo lo canta
  Ella y los negativos no tienen efecto. Ese LoRA aprendió los tokens de la toma 24 sin ABC ni texto y pesa más que
  el estilo y el negativo.
- El LoRA de estilo entrenado sobre la instrumental separada de la toma 24 metió una reverb muy notoria y tampoco deja
  actuar a los negativos.
- Quitar del LoRA las capas 10, 13, 16 y 19 (archivo filtrado, misma fuerza 0.6): lo más parecido a la toma 24, pero
  otra vez solo Ella.
- LoRA solo en las secciones de Ella (las de El regeneradas sin LoRA y con su negativo): la instrumentación cambió
  demasiado y siguió solo Ella; la historia hecha con LoRA amarra la voz.
- El LoRA solo en el conditioning de la etapa 2 (tokens sin LoRA) casi no cambia el audio (0.997): lo que aporta el
  LoRA entra por los tokens. «Con la cortina entreabierta» (1:40) sigue femenina en el 0-shot sin género con negativos.
- **Ojo, las dos pruebas siguientes no son instrumentales reales** (dueño, 2026-11-08): `sectionToInstrumental` pasa la
  melodía de la voz a la línea `Ins`, o sea convierte la voz en instrumento. Una instrumental real deja la línea `Vocal`
  en silencio y la línea `Ins` como estaba.
- Instrumental desde el ABC (todas las secciones con `sectionToInstrumental`, letra `(instrumental)`, mismo LoRA
  filtrado y mismas condiciones que la anterior): sale otra canción, con un estilo completamente diferente. Sin letra ni
  melodía en la voz, los tokens se generan de nuevo y el LoRA ya no arrastra al sonido de la toma 24.
- Toma 24 instrumental desde el ABC, sin LoRA y con todo lo demás igual a la toma 24 (proyecto «NTP Exp 17 - Toma24
  instrumental sin voces», toma 26): la pista de voz separada queda en silencio desde 0:20 (-75 dB). Copiar a la toma 24
  la capa 10, V, head 1 de esa instrumental en las filas de tokens (`kvswap.py render ... 10 v 1-1 "" 1`, prefijos de
  distinto largo alineados por cuadro) quita la voz desde 0:20, pero la banda queda igual a la de la instrumental (mel
  0.93-0.98) y lejos de la toma 24 (0.38-0.78): ese canal lleva la banda y la voz juntas (2026-11-08, medido).
- **Contexto de otra canción** (`section_contexts`, 2026-11-08, oído del dueño). Canción de prueba Chamarra con el Verse 1
  de la toma 24 (Ella) antes de Verse 1 y Chorus, y el Verse 2 (El) antes de Verse 2 y Chorus 2:
  - Con el LoRA y los estilos por sección de la canción de prueba (Exp 18): el estilo sí pasó, la voz no; la voz da
    brincos raros. La toma 1 sin contexto sale bien.
  - Con la configuración de la toma 24 (sin LoRA, positivo sin género, negativo con la voz contraria por sección;
    Exp 18b): suena muy rara, como si no tuviera letra, aunque la letra sí se envió. La voz se parece un poco más a la de
    la toma 24, sin ser concluyente.
  - Probable causa, sin medir: los tokens del contexto cantan otra letra («Next day to the sun», «Dejaste la puerta
    abierta») y YuE2 pierde en qué parte de la letra va.
- **Inicio fijo** (`section_tokens` más corto que la sección; Exp 19, 2026-11-08, oído del dueño): toma 24 intacta y en
  el Bridge 2 su propio inicio hasta la entrada de la voz (1:41.24) más 1 s de El del render "desde cero solo El", con el
  resto muestreado. Sale una voz masculina distinta a la de El y la sección cambia completamente de ritmo. El dueño lo
  deja aquí por ahora.
- La receta de capas con donantes generados con negativo da voces más claras, pero las divergencias de generación se
  notan demasiado: no sirve.
- Cambiar el encabezado de la letra (`[Verse 2]` frente a `[Verse 2 – Her]`) cambia los tokens tanto como volver a
  generar sin cambiar nada.

### Canción nueva con la receta de la toma 24 (2026-11-09, oído del dueño)
- Meta: tres canciones nuevas de Nadie te pregunto con el mismo estilo y **las mismas voces** que la toma 24, para
  probar después el donante de K/V desde tokens congelados. Proyectos «NTP - Visto a las 3 07», «NTP - La ultima combi»
  y «NTP - Todavia huele a ti» (F#m, 192, misma estructura).
- «Visto a las 3 07», toma 1, con la receta del Exp 10 (sin LoRA, positivo sin género, negativo con la voz contraria por
  sección): **todo lo canta Ella, el estilo no coincide con la toma 24 y las voces son otras.** Lo que en la propia
  canción daba casi la toma 24 no se traslada a una letra y melodía nuevas.
- Error a no repetir: esa toma se anunció como "el estilo de la toma 24" y llevaba el estilo sin género del Exp 10. El
  estilo de una toma es el que ella guarda (`takes[n].style`, `sectionStyles`, `sectionSeeds`), no el del proyecto: el
  proyecto «El amor no es lo tuyo» hoy tiene otro estilo (una línea, sin la segunda) y el LoRA `hz3_luna_pop` a 0.3
  en su formulario, y la toma 24 se hizo sin LoRA.
- El master de «El amor no es lo tuyo» no se perdió (verificado 2026-11-09): la toma 24, sus 10 secciones de tokens y
  su audio están intactos e idénticos en el proyecto y en su copia; `input/el_amor_no_es_lo_tuyo_take24.flac`
  (2026-10-23) es el export que suena en `El_amor_no_es_lo_tuyo_VHS_v3.mp4` (correlación 0.997). En la carpeta de
  h3vn solo están los videos; el `.mixmash` vive en `output/HZ3-YuE2/studio/`.
- «Visto a las 3 07», toma 2, con lo que la toma 24 guarda (su estilo de dos líneas, sus estilos y semillas por
  sección por nombre, sin LoRA ni negativos): "se escucha mucho mejor", pero el reparto salió instrumental, Ella, El,
  Ella, Ella, Ella, Ella, y la voz de El "aún tiene mucha diferencia con la de la toma 24" (dueño).
- Concepto de la banda (dueño, 2026-11-09): **el vocalista es El**; Ella es la que habla en spanglish, más como voz en
  off.
- Cómo entrena hoy el LoRA de estilo (`_train_style_lora`, leído 2026-11-09): el prompt de entrenamiento es
  `disparador, in the style of disparador. estilo` más la letra, **sin ABC**, y luego los tokens. Al cantar, el prompt
  sí lleva ABC. Con `section_tokens` cada sección se aprende bajo su estilo y las anteriores son solo contexto.
- LoRA de un solo cantante (`scratch/take_style_lora.py --only "Verse 2,Bridge,Bridge 2"`, `hz3_ntp_el`, 150 pasos):
  aprende solo las secciones de la toma 24 que canta El. Toma 3 de «Visto a las 3 07»: toma 2 intacta y Verse 2,
  Bridge y Chorus 2 vueltos a cantar con ese LoRA a 0.6, mismas semillas y estilos. Veredicto del dueño: "se acerca más pero seguimos al revés en la voz". Reparto oído:
  instrumental, Ella, El, Ella, El, dueto con foco en El, Ella (voz en off). El LoRA cambió Bridge y Chorus 2 a El;
  el Verse 2 siguió con Ella.
- **Reparto que el dueño quiere en «Visto a las 3 07»:** Intro instrumental, Verse 1 El, Chorus Ella, Verse 2 El,
  Bridge El, Chorus 2 dueto con foco en El (como quedó en la toma 3), Outro Ella.
- Auditoría de lo que las tomas 2 y 3 y el LoRA `hz3_ntp_el` no aplican de lo ya medido (2026-11-09):
  - Las tomas 2 y 3 llevan `duet` y los dos géneros en el estilo global y en todas las secciones (es lo que guarda la
    toma 24), y el estilo de Verse 1 pide `young female duet vocal`. El reparto de la toma 2 (Ella, El, Ella) es la
    alternancia de `duet` empezando por mujer, no lo que dicen los estilos por sección.
  - Ninguna lleva negativos. El negativo con la voz contraria es lo que dio la voz más clara.
  - El registro no separa a los cantantes: en la toma 24 y en «Visto» todas las secciones cantadas están entre `A` y
    `e`, las de El y las de Ella por igual.
  - El LoRA se entrena con otro prompt que el de cantar (sin ABC, con «in the style of»; al cantar el Studio manda
    `disparador, estilo` y el ABC), sobre las 28 capas completas. Nunca se probó un LoRA solo en las capas 10, 13, 16
    y 19 (quién canta y feeling); solo se probó quitarlas.
  - De los 51 s con que se entrenó `hz3_ntp_el`, unos 20 s son instrumentales (la primera mitad de Bridge y de
    Bridge 2) aprendidos bajo un estilo que dice `male lead vocal`.
  - Ya medido antes: un LoRA de la toma 24 anula los negativos, y un LoRA con estilos por sección no decide quién
    canta en una melodía nueva.
- Toma 4 de «Visto a las 3 07» (`input/ntp3_cast.js`): sin LoRA, estilo general sin género ni `duet`; Verse 1, Verse 2
  y Bridge con el estilo de El y el de Ella de negativo; Chorus y Outro con el de Ella y el de El de negativo; mismas
  semillas. Intro (toma 2) y Chorus 2 (toma 3) congelados. Veredicto del dueño: **todo lo canta El** y el Chorus 2 suena raro.
  El estilo de Ella con El de negativo no cambió al cantante en Chorus ni en Outro después de un Verse 1 de El: la
  historia amarra también aquí. Un Chorus 2 congelado, hecho con LoRA y tras otra historia, no encaja en la toma nueva.
- Toma 5 de «Visto a las 3 07» (`input/ntp3_duet.js`, 2026-11-10): toma 4 intacta en Intro, Verse 1, Verse 2 y Bridge.
  Chorus y Outro vueltos a cantar con el estilo de Ella más la línea `duet` de la toma 24 a la vista (negativo: El);
  Chorus 2 vuelto a cantar con el estilo de El (negativo: Ella). Sin LoRA, mismas semillas. Veredicto del dueño
  pendiente.
- Componer respeta `K:` y `Q:` cuando el proyecto ya tiene la cabecera del ABC y `Keep` activo. En 15 intentos siempre
  metió un `pre-chorus` entre Verse 2 y Chorus 2.

## LoRA de estilo

- Receta en uso: `HZ3_YuE2_AudioToLoRA` en modo style sobre los tokens de una toma aprobada, 150 pasos, rank 32,
  alpha 64, lr 5e-4, fuerza 0.6 al usarlo (`GUIA_LORA_YUE2.md` §0). El botón `Freeze voice` del Studio aún usa la
  receta vieja (joint/voice, fuerza 1).
- El Studio antepone el disparador del LoRA al estilo; no escribas "in the style of".
- En Luna Pop el LoRA solo no bastaba; se reusaban los tokens de las tomas (dueño, 2026-11-07).
- Un LoRA con captions por sección no decide quién canta: en melodía nueva todas las voces salieron mujer (2026-10-24).

## Componer y estructura

- YuE2 canta unas 10-14 sílabas por compás de 4/4 (unas 3.6 por segundo cantadas, 4.6 habladas). Si una sección tiene
  más compases de los que su letra necesita, repite líneas de secciones anteriores. Recorta cada sección a lo que
  piden sus sílabas (`reshape` en `input/estratega_v3.js`) (2026-10-22).
- Componer funde bloques repetidos (Intro = Verse 1), une versos contiguos y renombra o borra secciones; nunca
  respetó una letra de 10 secciones en 22 semillas. Recomponer desde una sección se descarrila. Lo que funcionó:
  letra sin bloques repetidos, elegir la versión de ABC con notas más cerca de las sílabas y partir el verso largo
  con marcadores `% Nombre` (2026-10-24).
- Componer ignora la tonalidad y el BPM del estilo: el piloto de NTP pidió F#m 192 y salió D mayor 125 (2026-10-24).
- Pilotos navideños (2026-12-04, `input/navidad_driver.js`). La cabecera `X/T/M/L/Q/V/K` del ABC se escribió antes de
  componer, con `Keep` activo. Las 22 composiciones salieron en la tonalidad y el BPM pedidos (Bb 88 y D 124). Cada
  composición tarda unos 9 s.
  - Letras con coros distintos entre sí (sin bloques repetidos):
    - «Luces de diciembre» (10 secciones): los nombres coincidieron en 1 de 6 semillas (la 601), con notas y sílabas a
      ±5 en todas.
    - «Volver en diciembre»: en 16 semillas YuE2 nunca escribió `% Bridge` para un puente con letra `(instrumental)`;
      siempre lo llamó `interlude`, en el mismo lugar. Basta con renombrar ese marcador.
  - El último compás del interludio lleva casi siempre 4-5 notas: es la anacrusa del coro siguiente, no voz sobre el
    solo.
  - El `Outro` de una sola línea salió con 0-1 notas en 9 de 16 semillas.
- «Grano por grano» (El Estratega Maestro, 2026-12-20), letra de 9 secciones con Verse 2 medio hablado y Bridge
  hablado, cabecera fija con `Keep`. Las composiciones respetaron siempre `K:` y `Q:`. Pero salieron las 9 secciones en
  orden solo 1 de 9 veces a 79 BPM y 1 de 36 a 92 BPM. El Bridge hablado casi siempre falta o sale como `interlude`, y a
  veces el Verse 2 también. La que sí salió a 92 BPM trae una Intro de 50 s para una frase hablada, y el Outro (4
  versos cantados) sin notas.
- **Por qué la letra, el ABC y lo cantado no coinciden** (misma canción, 2026-12-21; voces transcritas con Whisper
  large-v3, tiempos con 1-2 s de error):
  - YuE2 recibe siempre la letra completa y el ABC completo, por separado. El ABC solo fija cuánto dura cada sección;
    nada amarra una sílaba a una nota ni una estrofa a sus compases.
  - Con compases de sobra no espera: sigue con la letra. Toma 4: la Intro hablada acabó en 0:19, cantó el Verse 1 ahí
    mismo, sobre silencios, y al llegar las notas del Verse 1 (0:49) ya iba al final del Chorus 1. Acabó toda la letra
    en 2:52 y repitió el Outro hasta 3:49. (Antes se anotó que el Outro no se cantaba: era falso, se cantó antes.)
  - Mover el inicio de una sección (arrastrar o `One bar earlier/later`) mueve solo el marcador del ABC: la letra se
    queda con el nombre y las notas pasan a la sección vecina. De la toma 4 a la 13 los 102 compases son idénticos y
    solo cambiaron los marcadores: el Verse 1 quedó con 0 notas para unas 80 sílabas, y el Verse 3 con 23 compases y 150
    notas para unas 87. En la toma 13 el Verse 3 y el Bridge se cantan dos veces.
  - El aviso de notas contra sílabas del Studio no sale en una sección sin notas, ni avisa de compases de sobra.
    (Corregido el mismo día: ahora avisa de las dos cosas, y `Remove bars…` quita compases intermedios.)
  - Toma 14 (rama «letra y melodia alineadas»): marcadores de vuelta en su melodía, Intro de 18 a 9 compases, Outro con
    la segunda vuelta del Chorus 3, y notas parecidas a las sílabas en todo lo cantado. Mejora, pero no basta: la voz
    entra 4-6 s antes en Verse 1 y Chorus 1, unos 20 s antes en Verse 3, el Bridge se dice dos veces y el Outro se
    repite. Se debía haber aplicado lo ya medido el 2026-10-22 (abajo, «Componer y estructura»): lo que cuenta son los
    **segundos** que pide la letra, no igualar notas y sílabas. Con esa cuenta la toma 14 todavía tenía el doble de
    compases de los necesarios en los coros y el Outro.
  - Toma 15 (2026-12-22): igual a la 14, pero cada sección se muestreó viendo la letra solo hasta ella misma y el ABC
    completo. **No sirve:** balbucea al entrar (0:00-0:19), se atrasa en vez de adelantarse (Verse 1 en 0:50 y no en
    0:23), repite versos y termina sin cantar el Chorus 3 ni el Outro. El código no se quedó en el nodo. Una sola toma.

## Sonido de nuestras mezclas contra grabaciones comerciales (2026-12-22, medido; falta el oído del dueño)

- Lo que se entrega hoy es la mezcla cruda con un limitador a -1 dBFS; nunca se ha masterizado.
- 6 canciones nuestras contra 10 comerciales de la biblioteca del dueño (medianas; scripts en `scratch/mezcla/`):
  - 1-2 kHz: 4 dB menos que las comerciales; 2-4 kHz: 2 dB menos. 20-60 Hz: 2.5 dB más.
  - Más estrechas: los lados quedan 5 dB más abajo en 120-2000 Hz.
  - Menos contraste entre partes: rango de sonoridad (LRA) 4.3 contra 7.6.
  - Sin problema: volumen (-13 LUFS), transitorios, agudos y nivel de la voz contra la banda (4 nuestras contra 5).
    La banda sí queda corta entre 250 y 2000 Hz: la voz la rebasa por 7-15 dB; en las comerciales, por 1-14.
- Armonía (acordes oídos contra los del ABC, por compás; al azar acierta 21-33 %): NTP toma 24, 97 % con medio compás de
  adelanto; Raúl, 77 % en su sitio; Inés, 69 %; Grano toma 18, 80 % con **dos compases de adelanto**. La banda se
  adelanta junto con la voz: el arreglo es correcto, los tiempos del ABC no. Afinación y tempo de Grano 18: +1 cent, 92.3.
- «Grano por grano», rama «recorte intro completa», toma 18 (2:36): con el recorte por segundos canta toda la letra una
  vez y en orden. Una Intro hablada con pausas necesitó 8 compases (21 s); con 7 se saltó la primera frase.

- **El recorte no obliga a perder el inicio congelado** (dueño, 2026-12-23). En la toma 18 se volvió a muestrear todo y el
  dueño la rechazó: "no se parece en nada a lo que ya teniamos"; "quitaste el cache congelado del inicio, eso fue
  principalmente el problema, no el recorte". Su toma 13 tenía Intro, Verse 1 y Chorus 1 conservados, cantaban su letra
  completa y en orden, y la Intro y el Verse 1 duraban lo mismo que en la 18. Antes de recortar: transcribe la toma del
  dueño, conserva (🔒) desde el inicio todo lo que esté bien y recorta solo desde donde falla.
  - Tomas 19-21 (rama «inicio toma 13 congelado»): esas tres secciones de la 13 y el resto recortado. Inicio parecido a
    la 13 en 0.955 (mel; la 18, 0.50), y al exportar suena el propio audio de la 13. La letra sale completa, en orden y
    sin estrofas repetidas. El Outro necesitó 13 compases (6 y 10 lo cortaban): canta un verso cada 5 s. Falta el oído del
    dueño.

- **Recortar por segundos no puede romper la frase musical** (dueño, 2026-12-23: el ABC recortado "no es mejor que el ABC
  que ya teniamos, de hecho es muy simplon"). Su coro es de 8 compases (Em Am D7 G C B7 B7 Em): cuatro frases, una por
  verso, con respuesta del instrumento. Los recortes de las tomas 16-21 lo dejaron en 4, sin C-B7-Em. Antes de quitar
  compases cuenta frases contra versos; quita bloques repetidos o compases sobrantes al final, nunca media frase.
  - Rama «ABC de la toma 13 sin repeticion»: los compases de la toma 13 tal cual, menos el bloque de 0:57 a 1:39 (16) y
    el último del Verse 2. 85 compases, 3:42.
  - Con ese ABC, que la voz se apure depende de la semilla. En la toma 22 el Verse 2 acababa antes que su sección, la voz
    adelantó el coro y al final repitió letra. Quitado ese compás, 1 de 4 semillas del Chorus 2 (la 262) cantó cada verso
    en sus 2 compases, y después el resto cayó en su sitio con las 3 semillas probadas.
  - Método: `Regenerate section` en orden, varias semillas, transcribir por compás la voz separada, fijar la primera
    versión que coincida y seguir con la sección siguiente. Falta el oído del dueño.

## Decoders: prueba a ciegas (2026-12-22, oído del dueño en monitores)

- Mismos tokens y latentes, a -16 LUFS, letras sorteadas y claves abiertas después del segundo veredicto. El decoder
  normal repitió las dos tomas exactas (correlación 1.0). Audio y claves: `scratch/decoders/`.
- «Volver en diciembre», toma 1: cadena 256 y normal a 32 bits, «con más profundidad»; x3 v2, «un poco más bassy»; en
  general poca diferencia.
- «El amor no es lo tuyo», toma 24: normal 32 bits («más pulido») > x3 v2 («profunda») > normal 16 bits («más bassy») >
  cadena 256 («la más flat y un poco lejana»). Entre las tres primeras la diferencia «no es mucha».
- **Se queda el decoder normal.** El normal a 16 y a 32 bits difieren 57-58 dB por debajo de la música, casi el mismo
  audio, y aun así quedaron primero y tercero: el orden entre los tres primeros no es concluyente. Lo claro es el último:
  la cadena 256 trae 3.4-3.7 dB menos en 60-100 Hz y unos 4 dB más de lados contra centro en las dos canciones.
- Las líneas de 6 y 12 kHz casi desaparecen con la cadena 256 (menos de 1 dB), pero el dueño no las señaló en ninguna.

## Fuentes externas sobre YuE2 (leídas 2026-12-22; lo de los decoders se probó, arriba)

- **Decoders.** Todos usan los mismos latentes: no cambian modelo, tokens, voz ni LoRAs, solo el último paso.
  - `goldhub/YuE2-VAE-RS-x3` (Ruach Studio): reentrena el decoder contra un rizado de 100 Hz y líneas en 6 y 12 kHz del
    normal. Versiones x3 v1, v2, v3.1 y v3.2, y desde el 2026-12-13 la «cadena 256» (U1 + D256), que su autor prefirió
    de oído en 18 de 19 y pone primera; x3_v2 es su opción neutra. Son mediciones y oído del propio autor. Costos que
    declara en x3: menor fidelidad de onda (SI-SDR) y decodificar tarda el doble. Solo float32 y 60 cuadros de contexto
    por lado. El cargador de VAE de ComfyUI no lo lee bien; trae sus propios nodos (la cadena 256, solo PyTorch).
  - `Mothersuperior/YuE2-Vae-merge-0.666`: mezcla del decoder normal y el legacy; sin mediciones publicadas.
  - Medido aquí en 5 mezclas nuestras (tomas 1 y 14 de Grano, piloto de Raúl y de Inés, toma 24 de NTP): exceso sobre las
    frecuencias vecinas de 1.7-6.0 dB en 6 kHz y 3.3-6.9 dB en 12 kHz, contra -1.8 a 2.6 en otras frecuencias. Existe,
    pero es pequeño.
  - Nuestro ComfyUI decodifica en fp16 (`VAE load device ... dtype: torch.float16`). `--fp32-vae` lo cambia sin
    descargar nada; según Ruach el error de fp16 queda 38-40 dB bajo la música.
- Licencia: m-a-p permite a creadores individuales publicar y monetizar canciones hechas con YuE2 (`MODEL_LICENSE` de
  GitHub, 2026-09-16), y Ruach extiende ese permiso a sus decoders. Los LoRA de terceros van aparte.
- Lo demás que se encontró ya se sabía aquí: la octava decide el registro (2026-10-02), el estilo no elige la voz, la
  historia la amarra, el CFG 1.0 y 3.0 ya se oyeron (2026-11-08), y volver a cantar en automático es una idea descartada
  en `DISENO_STUDIO.md` §4. El dueño no ve necesario cambiar de modelo (2026-12-22).

## Gusto del dueño (por artista)

- Raúl Mora (bolero navideño): la voz de la toma 1 de «Volver en diciembre» está aprobada ("Está bien Raúl", dueño,
  2026-12-04). Se hizo sin LoRA, con el estilo de la ficha palabra por palabra, Bb 88, semilla de composición 301 y
  semilla de render 60. Es la canción concepto del álbum; de sus tokens sale el LoRA `hz3_raul_mora` (disparador
  `raul_mora`, 0.6).
- Cali Moshi: verso con métrica y rima constantes, juegos de palabras, mezcla de líneas cantadas y medio habladas; sin
  secciones enteras de melodía libre; final compuesto, sin fade (2026-10-16).
