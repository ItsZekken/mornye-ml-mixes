<p align="center">
  <img src="assets/icon.png" alt="Mornye ML Mixes" width="144" height="144" />
</p>

# Mornye ML Mixes

Extensión de **Machine Learning 100% embebido en JavaScript** para **Mornye** (runtime QuickJS en Rust), sin servidores externos, sin claves API privadas y sin dependencias de terceros en tiempo de ejecución.

Analiza tu historial público de **ListenBrainz**, lo enriquece con metadatos y etiquetas de **MusicBrainz / Cover Art Archive** y resuelve portadas HD, duraciones, tracklists e ISRCs con la API pública de **Deezer** para construir un feed personalizado de mixes, álbumes y pistas relacionadas directamente dentro de Mornye.

---

## Características principales

- **100% local y embebido**: todo el entrenamiento (TF-IDF, sesiones, PPMI, perfil circadiano, Spherical K-Means, scoring híbrido, MMR y secuenciación) corre de forma síncrona dentro del motor QuickJS de Mornye.
- **Cero claves API**: solo necesitas tu nombre de usuario público de ListenBrainz (por ejemplo, `ItsZekken`).
- **Feed de Explorar personalizado (`getHomeFeed`)** con saludo adaptado a la hora local y 4 secciones:
  1. **Mix para este momento**: playlist adaptada dinámicamente a tu franja horaria actual (*mañana*, *tarde*, *noche* o *madrugada*) sin reentrenar el modelo.
  2. **Tus Mixes por Clúster**: entre 3 y 5 mixes descubiertos automáticamente mediante Spherical K-Means, con nombres descriptivos basados en tags discriminativos y porcentaje real de descubrimiento.
  3. **Álbumes recomendados para tu semana**: álbumes priorizados por decaimiento temporal reciente y afinidad por escucha de álbum completo.
  4. **Descubrimiento profundo de álbumes**: recomendaciones con mayor peso de filtrado colaborativo y novedad, filtrando álbumes saturados recientemente.
- **Pistas relacionadas (`getRelatedTracks`) y búsqueda (`searchTracks`)**: genera recomendaciones coherentes a partir de una o varias pistas semilla usando similitud vectorial, matriz PPMI y re-ranking MMR.
- **Caché persistente inteligente**: guarda el modelo entrenado y metadatos en el almacenamiento interno de Mornye para que las cargas sucesivas sean instantáneas hasta que venza el TTL configurado.

---

## Instalación en Mornye

### Prerrequisitos

- **Mornye `>= 5.3.0`** (PC o Móvil).
- Una cuenta pública en **[ListenBrainz](https://listenbrainz.org/)** con escuchas registradas.

### Opción 1: Añadir repositorio de extensiones en Mornye (Recomendada — PC y Móvil)

1. Abre Mornye y ve a **Ajustes → Extensiones → Añadir repositorio de extensiones** (o **Repositorios**).
2. Introduce la URL de este repositorio:
   ```text
   https://github.com/ItsZekken/mornye-ml-mixes
   ```
   *(Mornye resuelve automáticamente el archivo `registry.json` de la rama `main` y verifica el checksum SHA-256 del paquete `.sflx` publicado en GitHub Releases).*
3. Busca **Mornye ML Mixes** en la categoría *Integraciones* y pulsa **Instalar**.

### Opción 2: Instalar manualmente el archivo `.sflx` (PC y Móvil)

1. Descarga `mornye-ml-mixes.sflx` desde la sección **Releases** del repositorio (o compílalo tú mismo con `npm run build` para obtener `dist/mornye-ml-mixes.sflx`).
2. **En PC (Windows / macOS / Linux)**:
   - Abre Mornye y ve a **Ajustes → Extensiones**.
   - Pulsa **Instalar desde archivo (`.sflx`)** y selecciona `mornye-ml-mixes.sflx`.
3. **En Móvil (Android / iOS)**:
   - Copia o descarga `mornye-ml-mixes.sflx` en tu dispositivo.
   - Abre Mornye → **Ajustes → Extensiones → Instalar desde archivo** y elige `mornye-ml-mixes.sflx`.

### Configuración inicial

1. En Mornye, abre **Ajustes → Extensiones → Mornye ML Mixes**.
2. Introduce tu **Usuario de ListenBrainz** (por ejemplo, `ItsZekken`).
3. Pulsa **Probar conexión** para verificar que tu perfil existe y tiene escuchas públicas.
4. *(Opcional)* Ajusta el límite de historial, el número de clústeres, el peso de exploración y la vigencia de caché.
5. Activa la extensión como proveedor de metadatos / Explorar y pulsa **Reentrenar modelo ML** (o abre directamente la pestaña **Explorar**).

---

## Configuración disponible

Todas las opciones están declaradas en [`manifest.json`](manifest.json):

| Clave | Tipo | Opciones | Por defecto | Descripción |
| :--- | :--- | :--- | :--- | :--- |
| `listenbrainz_username` | `string` (obligatorio) | — | *(vacío)* | Tu nombre de usuario público en ListenBrainz (p. ej. `ItsZekken`). |
| `history_limit` | `select` | `200`, `500`, `1000` | `500` | Cantidad máxima de escuchas recientes usadas para entrenar el modelo. |
| `num_clusters` | `select` | `3`, `4`, `5` | `4` | Cantidad de mixes de gustos generados mediante Spherical K-Means. |
| `exploration_weight` | `select` | `0.2`, `0.4`, `0.6`, `0.8` | `0.4` | Equilibrio entre afinidad con tu historial (`0.2`) y descubrimiento/diversidad MMR (`0.8`). |
| `cache_ttl_hours` | `select` | `6`, `12`, `24`, `48` | `12` | Horas que se reutiliza el modelo entrenado antes de reentrenarse automáticamente. |

### Acciones manuales

| Botón | Método JS | Descripción |
| :--- | :--- | :--- |
| **Probar conexión** | `testConnection` | Comprueba que el usuario de ListenBrainz existe y tiene escuchas públicas disponibles. |
| **Reentrenar modelo ML** | `retrainModel` | Fuerza un reentrenamiento completo de clústeres, perfil circadiano, mixes y álbumes. |
| **Limpiar caché** | `clearCache` | Borra el modelo persistido y toda la caché local de proveedores en `storage`. |

### Permisos declarados

- **Red (`permissions.network`)**: únicamente `api.listenbrainz.org`, `labs.api.listenbrainz.org`, `musicbrainz.org`, `coverartarchive.org` y `api.deezer.com`.
- **Almacenamiento (`permissions.storage`)**: `true`, usado para guardar el modelo entrenado y la caché con TTL.
- **Capacidades**: `homeFeed: true`, `relatedTracks: true`, `networkTimeoutSeconds: 60`, `actionTimeoutSeconds: 120`.

---

## Arquitectura del motor ML embebido

```mermaid
flowchart LR
    LB["ListenBrainz API + Labs\n(listens, stats, CF, similar artists)"] --> ENRICH["Enriquecimiento\nMusicBrainz + Deezer + CAA"]
    ENRICH --> FEAT["Ingeniería de características\nTF-IDF · Sesiones · PPMI · Circadiano · Fatiga"]
    FEAT --> KM["Spherical K-Means\n(k-means++ + TF-IDF naming)"]
    KM --> SCORE["Scoring híbrido\n(coseno + CF + hora + PPMI - fatiga)"]
    SCORE --> MMR["Re-ranking MMR\n(diversidad + max 2/artista)"]
    MMR --> SEQ["Secuenciación fluida\n(vecino más cercano por coseno)"]
    SEQ --> FEED["Home Feed + Playlists\nÁlbumes + Related Tracks"]
```

### Módulos de Machine Learning (`src/ml/`)

1. **Vectores dispersos y TF-IDF (`src/ml/vectors.js`)**
   - Construye vectores dispersos JSON-serializables combinando tags/géneros/subgéneros, cubetas de década (`decade:1990s`) y señales de co-ocurrencia (`co:<artista>`).
   - Aplica ponderación IDF suavizada $\text{idf}(t) = \ln\!\left(\frac{N + 1}{\text{df}(t) + 1}\right) + 1$ y normalización L2 para que todos los vectores vivan en la hiperesfera unitaria.

2. **Sesiones, decaimiento temporal, PPMI, perfil circadiano y fatiga (`src/ml/sessions.js`)**
   - **Decaimiento exponencial**: pondera cada escucha por antigüedad con $w(t) = e^{-\lambda \Delta t}$ ($\lambda = 0.035$ por día).
   - **Segmentación de sesiones**: agrupa escuchas ordenadas cronológicamente y abre una nueva sesión cuando hay una pausa $> 1800\text{ s}$ (30 minutos).
   - **Matriz PPMI**: calcula información mutua puntual positiva (Positive Pointwise Mutual Information) de co-ocurrencias artista–artista y álbum–álbum dentro de sesiones reales.
   - **Perfil circadiano**: aprende 4 vectores normalizados según la hora local (`gobackend.getLocalTime()`): `morning` (05–11), `afternoon` (12–17), `evening` (18–22) y `late_night` (23–04).
   - **Afinidad por álbum completo**: detecta rachas de $\ge 4$ pistas consecutivas distintas del mismo álbum para potenciar las recomendaciones semanales de álbumes.
   - **Fatiga / saturación**: calcula $p_{\text{fatiga}} \in [0, 1]$ para pistas, álbumes y artistas reproducidos en exceso durante los últimos 7 días.

3. **Spherical K-Means y nombrado automático (`src/ml/kmeans.js`)**
   - Agrupa entidades musicales ponderadas en $k \in \{3, 4, 5\}$ clústeres usando inicialización determinista `k-means++` sobre distancia coseno $1 - \cos(x, c_k)$ con recuperación automática de clústeres vacíos.
   - Genera nombres únicos y legibles (por ejemplo, *"Indie Rock & Dream Pop"* o *"90s Boom Bap & Jazz Rap"*) mediante TF-IDF discriminativo del clúster frente al corpus global.

4. **Scoring híbrido (`src/ml/scorer.js`)**
   - Evalúa cada pista o álbum candidato mediante:
     $$\text{score} = \alpha \cdot \cos(x, c_k) + \beta \cdot s_{\text{cf}} + \gamma \cdot s_{\text{hora}} + \delta \cdot s_{\text{co}} - \eta \cdot p_{\text{fatiga}}$$
   - Incluye perfiles de pesos dedicados para mixes por clúster, **Álbumes recomendados para tu semana** (añadiendo boost de afinidad de álbum completo) y **Descubrimiento profundo de álbumes** (mayor peso en CF y novedad, excluyendo álbumes fatigados).

5. **Re-ranking diversificado MMR (`src/ml/mmr.js`)**
   - Implementa *Maximal Marginal Relevance* en $O(K \cdot N)$ con $\lambda_{\text{MMR}} = \text{clamp}(1 - \text{exploration\_weight},\ 0.15,\ 0.95)$ y límite estricto de pistas por artista (`maxPerArtist = 2`).

6. **Secuenciación fluida (`src/ml/sequencer.js`)**
   - Ordena cada mix comenzando por la pista ancla mejor puntuada y recorriendo vecinos más cercanos por similitud coseno, aplicando penalizaciones suaves para evitar artistas o álbumes consecutivos repetidos.

### Proveedores de datos síncronos (`src/providers/`)

- **`listenbrainz.js`**: validación de usuario, paginación con `max_ts`, estadísticas (`this_month` / `all_time`), recomendaciones CF (con fallback limpio ante `204 No Content`) y artistas similares de ListenBrainz Labs.
- **`musicbrainz.js`**: enriquecimiento de artistas, release-groups y grabaciones con `User-Agent` identificable, presupuesto estricto de peticiones por ciclo de entrenamiento, caché persistente de larga duración (7–14 días) y helper de portadas de Cover Art Archive.
- **`deezer.js`**: resolución de pistas, álbumes, tracklists completos verificados, top tracks por artista, portadas HD (`cover_xl`/`cover_big`) e ISRCs, con normalización de texto (diacríticos, `feat.`, ediciones remasterizadas y penalización de karaoke/tributos).

---

## Guía de desarrollo

### Requisitos

- **Node.js 22+** (no se requiere `npm install`; el proyecto tiene **cero dependencias**).

### Estructura del proyecto

```text
mornye-ml-mixes/
├── assets/
│   └── icon.png                # Icono 512x512 RGBA PNG empaquetado en el .sflx
├── manifest.json               # Manifiesto oficial de extensión Mornye
├── registry.json               # Índice de repositorio de extensiones para Mornye
├── src/
│   ├── index.js                # Adaptador de runtime QuickJS, pipeline ML y métodos públicos
│   ├── ml/
│   │   ├── vectors.js          # Vectores dispersos y TF-IDF L2
│   │   ├── sessions.js         # Decaimiento, sesiones, PPMI, perfil circadiano, álbumes y fatiga
│   │   ├── kmeans.js           # Spherical K-Means determinista y nombrado por clúster
│   │   ├── scorer.js           # Scoring híbrido de pistas y álbumes
│   │   ├── mmr.js              # Re-ranking MMR con control de exploración y tope por artista
│   │   └── sequencer.js        # Secuenciación por similitud coseno
│   └── providers/
│       ├── listenbrainz.js     # Cliente síncrono ListenBrainz API + Labs
│       ├── musicbrainz.js      # Cliente síncrono MusicBrainz + Cover Art Archive
│       └── deezer.js           # Cliente síncrono Deezer Public API
├── scripts/
│   └── build.mjs               # Bundler ES2020 y empaquetador .sflx reproducible (Node puro)
├── tests/
│   ├── ml.test.cjs             # Pruebas unitarias matemáticas del motor ML
│   ├── providers.test.cjs      # Pruebas offline con mocks HTTP para proveedores
│   └── extension.test.cjs      # Simulación completa del runtime QuickJS (src/ y dist/)
├── .github/workflows/ci.yml    # CI en Node 22 (build --verify, tests, validación .sflx)
├── package.json
└── LICENSE
```

### Comandos principales

```bash
# Compilar dist/index.js, dist/mornye-ml-mixes.sflx, .sha256 y dist/registry-entry.json
npm run build

# Compilar dos veces desde cero y verificar determinismo byte a byte (SHA-256 idéntico)
npm run build:verify

# Ejecutar toda la suite de pruebas offline con node:test
npm test

# Ejecutar build reproducible + pruebas completas
npm run verify

# Limpiar artefactos generados en dist/
npm run clean
```

### Empaquetado reproducible (`.sflx`) y registro

`scripts/build.mjs` implementa en Node 22 puro (sin dependencias externas):

1. **Bundler de archivo único**: fusiona `src/index.js` y todos sus `require('./...')` locales en un IIFE ES2020 independiente (`dist/index.js`) sin llamadas `require()`, `import`, `export`, `async`, `await` ni `Promise`, validado con `node --check`.
2. **Validación estricta de `manifest.json`**: comprueba todas las reglas del cargador Rust de Mornye (`name`, semver, `type[]`, `capabilities.actionTimeoutSeconds <= 120`, `settings`, límite de tamaño y `assets/icon.png` 512×512).
3. **Archivo `.sflx` determinista**: genera `dist/mornye-ml-mixes.sflx` como ZIP estándar (`ZIP_DEFLATED` nivel 9, fecha fija `2020-01-01 00:00:00` UTC, `create_system=3`, permisos Unix `0644`, entradas ordenadas `LICENSE`, `icon.png`, `index.js`, `manifest.json`).
4. **Checksum y entrada de registro**: escribe `dist/mornye-ml-mixes.sflx.sha256` y `dist/registry-entry.json` siguiendo el esquema de `mornyeapp/Mornye-Extension`. Puedes personalizar la URL de descarga al compilar mediante la variable de entorno `MORNYE_DOWNLOAD_URL`:

```bash
MORNYE_DOWNLOAD_URL="https://raw.githubusercontent.com/mornyeapp/Mornye-Extension/main/extensions/mornye-ml-mixes.sflx" \
  npm run build:verify
```

### Reglas del runtime QuickJS de Mornye

Al contribuir a `src/`:

- **Todo el código debe ser 100% síncrono**: QuickJS en Mornye no espera Promises en métodos del proveedor ni en acciones de botón. `scripts/build.mjs` rechazará cualquier `async`, `await`, `new Promise` o `Promise.*`.
- **Cero dependencias externas**: no añadas paquetes npm al runtime; todo debe resolverse mediante módulos relativos en `src/` y los globales de Mornye (`http`, `fetch`, `storage`, `gobackend`, `matching`, `log`, `utils`, `registerExtension`).
- **Límites de recursos**: mantén el estado persistido compacto (heap VM de 64 MiB) y respeta el presupuesto de red para que `getHomeFeed` (< 60 s) y `retrainModel` (< 120 s) terminen con holgura.

---

## Licencia

Distribuido bajo la licencia **MIT**. Consulta [`LICENSE`](LICENSE) para más información.
