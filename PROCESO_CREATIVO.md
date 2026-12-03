# Proceso creativo: de un artista nuevo a un álbum terminado

El camino para crear un artista y su álbum en HZ3 Studio. Se basa en lo medido en `EXPERIENCIAS_YUE2.md` y en las
reglas de `AGENTS.md`. Cada etapa termina en algo que el dueño aprueba antes de pasar a la siguiente.

Caso actual (2026-12-03): dos solistas navideños.

| Artista | Género | Álbum | Ficha |
|---|---|---|---|
| **Raúl Mora** | Bolero navideño con big band, crooner barítono, 84-92 BPM | *Volver en diciembre* | `output/HZ3-YuE2/artists/Raúl Mora.json` |
| **Inés Castro** | Pop latino navideño festivo, mezzo, 120-128 BPM | *Luces de diciembre* | `output/HZ3-YuE2/artists/Inés Castro.json` |

Cada uno es **solista**: una voz por artista es lo más estable en YuE2. Los duetos dependen de la historia y de la
alternancia de `duet` (ver "Voces" en `EXPERIENCIAS_YUE2.md`).

## Etapas

### 1. Ficha del artista *(aprueba el dueño)*
En `output/HZ3-YuE2/artists/<Artista>.json`, con los campos de las demás fichas:
- concepto y persona;
- voz, con un texto único que se repite igual en todas las secciones;
- instrumentación;
- plantilla de estilo (global y una línea por sección);
- estructura, tonalidades y BPM;
- reglas de letra.

El estilo va en inglés y la letra en español. La voz se describe con las mismas palabras en el estilo global y en cada
sección; solo cambia la intensidad. Nunca se escribe `duet`.

En el álbum (`studio/albums/<Álbum>.json`) va un solo cantante con ese texto y su registro. Todavía sin LoRA.

### 2. Repertorio *(aprueba el dueño)*
Una lista de canciones para el álbum (unas 10), cada una con título, tema en una frase, tonalidad y BPM dentro del
rango de la ficha, y su lugar en el álbum. La primera de la lista es el **piloto**: debe ser la canción más
representativa del artista, porque de ella sale su voz.

### 3. Letra *(aprueba el dueño)*
- Español mexicano, imágenes concretas, rima consonante en los coros y métrica constante en los versos.
- Encabezados solo con el nombre de la sección (`[Verse 1]`, `[Chorus 2]`), en el orden de la estructura de la ficha.
- Sin bloques repetidos: componer los funde (Intro = Verse 1, coros iguales).
- Tamaño por sílabas: YuE2 canta unas 10-14 sílabas por compás de 4/4. Si a una sección le sobran compases, repite
  líneas. Se calcula cuántos compases pide cada sección antes de componer.

### 4. Estilo
El global y los de sección se copian palabra por palabra de la ficha. Al estilo no se le agrega nada por detrás: todo lo
que se envía se ve en `What YuE2 receives`. Se usa `Estilos por sección desde [Sección]` para que cada sección tenga su
línea.

### 5. Partitura (ABC)
- Se escribe `K:` y `Q:` en la cabecera, con `Keep` activo, **antes** de componer: componer ignora la tonalidad y el
  BPM del estilo.
- `Generar ABC (YuE2)`. Luego, sección por sección, se revisa:
  - que los nombres coincidan con la letra;
  - que las notas alcancen las sílabas (`faltan` o `sobran N notas`);
  - el registro: Raúl en la octava baja (mayúsculas) e Inés en la media-alta (minúsculas). El registro decide al
    cantante más que el texto.
- Si sale mal, se prueba otra semilla de composición. No se recompone desde una sección: eso descarrila.

### 6. Piloto *(veredicto del dueño)*
- Una sola toma de la canción completa, sin LoRA y con `Harmonies` apagado.
- Se exporta con `Export FLAC` y se envía al dueño con las posiciones como m:ss.
- No se hace nada más hasta el veredicto. Si algo falla en una parte, se corrige con `Regenerate section` sobre esa
  sección; lo demás se congela.
- Si falla la voz completa, se cambia **una sola variable** por prueba, como la semilla o el texto de la voz, y se
  anota en `EXPERIENCIAS_YUE2.md`.

### 7. Canción concepto y LoRA del artista
- La toma aprobada se vuelve la **canción concepto** del álbum (`album.concept`) y la referencia de la ficha
  (`concept_song`).
- LoRA de estilo sobre los tokens de esa toma: `scratch/take_style_lora.py "<proyecto>" hz3_<artista> <disparador>
  --take N`, con 150 pasos, rank 32, alpha 64 y lr 5e-4 (`GUIA_LORA_YUE2.md` §0).
- El LoRA se asigna al cantante del álbum a fuerza 0.6.
- Segundo piloto: la canción 2 del repertorio con el LoRA, una toma, veredicto. Si la voz no se sostiene, se prueba
  0.3 frente a 0.6 en esa misma canción, cambiando solo la fuerza.

### 8. Álbum
- Las canciones restantes van con el driver (`razones_driver.js`: `runAlbum` o `runFromAbc` con ABC ya revisado). Cada
  una lleva el estilo de la ficha, el LoRA del cantante, su tonalidad y BPM, y se hace una toma 1.
- Se revisa canción por canción. Las secciones aprobadas se guardan con `🔒 Keep this take`; las demás se corrigen con
  `Regenerate section`.
- Todo cambio queda en el historial de la canción (ramas). Para experimentar se usa `Copy as new song`.

### 9. Entrega
`Export FLAC` de cada canción en su versión final. Luego vienen la portada, el video y la publicación, si el dueño los
pide.

### 10. Documentar
Lo que el dueño corrige o lo que se mide va a `EXPERIENCIAS_YUE2.md` (gusto por artista, voces). La ficha del artista
se actualiza con la toma concepto, el LoRA y los valores de muestreo aprobados.

## Puntos de aprobación

| Etapa | Qué aprueba el dueño |
|---|---|
| 1 | Ficha del artista |
| 2 | Repertorio |
| 3 | Letra de cada canción |
| 6 | Piloto: la voz del artista |
| 7 | Segundo piloto con LoRA |
| 8 | Cada canción del álbum |
