# RAGFlow: base de conocimiento científico

Instalación local de **RAGFlow v1.0.0** (etiqueta `v1.0.0`, 2026-11-06) para consultar `Papers/` desde el agente por MCP.

## Arquitectura

| Pieza | Dónde | Notas |
|---|---|---|
| Código RAGFlow v1.0.0 | `~/ragflow-research/src` | clon de la etiqueta; `docker/.env` con contraseñas aleatorias (copia original: `.env.orig`), chmod 600 |
| Stack Docker | proyecto compose `ragflow-research` | wrapper `~/ragflow-research/rf` (compose + `docker-compose.override.yml`) |
| Puertos publicados | solo `127.0.0.1`: 9380 (API + MCP), 9381 (admin), **8090 (web)** | ES, MySQL, MinIO, Kvrocks, NATS y TEI sin puertos en el host |
| Memoria | ES limitado a 3 GB (`MEM_LIMIT`); el stack usa unos 4,5 GB en reposo | el equipo tiene 14 GiB (se recomiendan 16 GB) |
| Embeddings | TEI en CPU, `BAAI/bge-small-en-v1.5@Builtin` | solo inglés. Docker no tiene NVIDIA Container Toolkit → `tei-gpu` no está disponible |
| LLM | Groq, instancia `groq-free`, `openai/gpt-oss-120b@groq-free@Groq` | solo para chat y Knowledge Compilation; la recuperación por MCP **no** lo usa |
| Usuario | `ecg-research@example.com` (usuario normal, no superusuario) | su único dataset es `Research-Papers`. La web envía RSA(Base64(contraseña)), así que el hash guardado corresponde a Base64(contraseña): para entrar por la API hay que cifrar igual que la web |
| Secretos | `~/.config/ragflow-research/secrets.env` (chmod 600) | `RAGFLOW_API_KEY`, `RAGFLOW_BASE_URL`, `GROQ_API_KEY`, credenciales del usuario |
| Contraseña superadmin | dentro del contenedor, `/ragflow/logs/admin_bootstrap_password.txt` | generada por RAGFlow; no se ha usado |
| MCP | `Clase/.mcp.json` → `http://127.0.0.1:9380/api/v1/mcp`, `Bearer ${RAGFLOW_API_KEY}` | servidor MCP oficial integrado en la API Go |

Dataset `Research-Papers`: id `7831845eac8c457b810e4edb754e0364`, parser integrado **`paper`** (DeepDoc, multicolumna, tablas a HTML), idioma inglés.

## Operación

```bash
~/ragflow-research/rf ps          # estado
~/ragflow-research/rf stop        # liberar RAM cuando no se use
~/ragflow-research/rf up -d       # arrancar (sano en ~20 s)
curl -sf http://127.0.0.1:9380/api/v1/system/healthz && echo OK
```

Para que Claude Code cargue el MCP, `RAGFLOW_API_KEY` tiene que estar en el entorno **antes** de abrir `claude` en este proyecto:

```bash
export RAGFLOW_API_KEY="$(grep '^RAGFLOW_API_KEY=' ~/.config/ragflow-research/secrets.env | cut -d= -f2-)"
```

## Sincronización (`tools/ragflow_sync.py`)

- La identidad de cada paper es el SHA-256 del PDF, guardado en `meta_fields` del documento en RAGFlow junto con `source_path` y los campos bibliográficos.
- Casos: nuevo → se sube y se parsea · misma ruta con hash distinto → se sube la versión nueva y se borra la copia antigua *en RAGFlow* · mismo hash con otro nombre → se omite como duplicado · borrado en local → solo se registra (con `--prune` se elimina la copia en RAGFlow).
- Los originales solo se abren en lectura. `research/originals_before.sha256` guarda los hashes previos a la integración (`sha256sum -c research/originals_before.sha256`).
- `research/sync_log.jsonl`: una línea JSON por acción, con hora UTC, hash y doc_id. Solo se añade, nunca se reescribe.
- `research/papers_registry.csv`: se reescribe en cada sincronización a partir del estado de RAGFlow (estado, número de fragmentos, doc_id). Las columnas `title, authors, year, doi, topics` se editan a mano y se conservan; tras editarlas, `--refresh-meta` las envía a RAGFlow.

Prueba de los 6 casos (2026-11-22, sobre una copia en el scratchpad y un dataset temporal ya borrado): nuevo → `new`; repetición → `unchanged`; modificado → `update` (sustituye el doc antiguo); copia con otro nombre → `skip_duplicate_local`; borrado → `missing_locally`; con `--prune` → `pruned`.

## Calidad de extracción (parser `paper`)

7 PDF → 1.065 fragmentos, 167.699 tokens; todos en estado `COMPLETED`.

| Elemento | Resultado |
|---|---|
| Páginas | cada fragmento lleva `positions` y cubre el documento entero |
| Secciones | se conservan los encabezados en el texto de los fragmentos; no hay un campo de sección aparte |
| Tablas | HTML con `<caption>`; valores correctos (Tabla 1 del LNO verificada contra el PDF), pero las cabeceras con celdas combinadas pueden salir desplazadas |
| Ecuaciones | texto plano, sin LaTeX; se pierden subíndices, superíndices y algunos símbolos → verificar en el PDF |
| Referencias | las listas bibliográficas quedan como fragmentos propios, con DOI cuando el PDF lo incluye (ref. [3] de STACOM verificada, p. 11) |
| Ruido | las páginas del *NeurIPS Paper Checklist* aparecen en consultas genéricas |

## Validación por MCP (cliente oficial `mcp` v2, `tools/mcp_validate.py`)

| Prueba | Consulta | Resultado |
|---|---|---|
| `tools/list` | — | `ragflow_retrieval`, `ragflow_list_datasets`, `ragflow_list_chats` |
| `ragflow_list_datasets` | — | solo `Research-Papers` ✅ |
| Dato concreto | error L2 del LNO en Darcy | Tabla 1, p. 7 (sim 0,60); fila LNO 0,49 ×10⁻² = PDF ✅ |
| Comparación | selección de sensores: PhySense vs STACOM (`document_ids`) | PhySense: gradiente proyectado (p. 5); STACOM: lead-gating con GNN y adyacencia RBF (p. 7) ✅ |
| Ecuaciones y métodos | teorema principal de Adcock; UQ de DINOZAUR | contexto del teorema y escalado O(k log k) (p. 3) ✅; para la UQ de DINOZAUR, la recuperación devolvió la introducción (p. 2–3) y no la descripción del método; con otra consulta (`keyword: true`) salieron los resultados de UQ (p. 9) ⚠️ Para métodos concretos hay que consultar con los términos del paper |
| Cita y página | Bacoyannis et al. 2021 | lista de referencias de STACOM, p. 11, DOI 10.1093/europace/euaa391 = PDF ✅ |
| Información ausente | cafeína y QT en deportistas | máximo 0,31 y fragmentos sin relación → "no está en las fuentes" ✅ (ver la advertencia sobre las puntuaciones en CLAUDE.md) |

## Knowledge Compilation: evaluación

La v1.0 trae 8 plantillas integradas (`page_index`, `tree` RAPTOR, `knowledge_graph`, `wiki`, `mind_map`, `timeline`, `session_*`). Se aplican mediante una **ingestion pipeline** (Parser → Chunker → Compiler → Indexer) configurada en la interfaz web (Agent → Ingestion pipeline) y asociada al dataset en modo pipeline.

**No se ha ejecutado** sobre `Research-Papers`, por tres motivos:

1. **Cuota de Groq gratuita** (límites oficiales que figuran como base del plan Developer en console.groq.com/docs/rate-limits; los de la cuenta gratuita pueden ser iguales o menores): `gpt-oss-120b` tiene 8K TPM y 200K TPD. Compilar requiere pasar todo el corpus (~168K tokens) por el LLM más los prompts y salidas, lo que equivale a varios días de cuota para `graph`/`wiki`. Además, cualquier petición de más de 8K tokens se rechaza.
2. Asociar una pipeline cambia el modo de parseo del dataset (de `paper` integrado a pipeline) y obliga a re-ingestar todo.
3. No he comprobado si los artefactos compilados se devuelven por `ragflow_retrieval`; la documentación solo dice que sirven como "información auxiliar" para la recuperación.

Recomendación: hacer un piloto con **`page_index`** (el más barato; índice jerárquico de secciones y páginas) en un dataset aparte con un solo paper (STACOM, 8,6K tokens), comprobar la calidad y si el resultado es accesible por MCP, y solo entonces decidir. Mientras tanto, `research/knowledge_map.md` cumple esa función de índice navegable, con evidencia citada por página.

## Mejoras pendientes

- `shortcut:` embeddings bge-small-en en CPU por falta de RAM y de acceso a la GPU desde Docker. Mejora: instalar NVIDIA Container Toolkit (requiere sudo y reiniciar Docker, lo que reinicia tus otros contenedores) y pasar a `tei-gpu` con `Qwen/Qwen3-Embedding-0.6B`. Implica cambiar el modelo de embeddings y re-parsear el dataset.
- `gpt-oss-20b` falló la verificación en Groq; solo se usa el 120b.
- Ningún PDF trae DOI impreso; las columnas `doi` y `year` (en la revisión) quedan como "no consta en el PDF".
