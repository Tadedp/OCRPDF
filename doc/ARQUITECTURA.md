# Arquitectura del Sistema — OCRPDF

**OCRPDF** desacopla la recepción de PDFs, el procesamiento OCR paralelo por página y la búsqueda *Full-Text* en tres servicios Docker (`server`, `redis` y `worker` escalable horizontalmente).

## 1. Vista general

```mermaid
flowchart TB
    CLI["Clientes CLI (ingest / status / search / list)"]

    subgraph Server["Contenedor: server"]
        GW["Gateway TCP (asyncio dual-stack IPv4/IPv6)"]
        IDX["Indexer (multiprocessing spawn, monohilo)"]
        GW <-->|"Pipe 1-a-1 (INGEST) + Event (db_ready)"| IDX
    end

    SQLITE[("SQLite + FTS5 (modo WAL)")]
    VOL[("Volumen /data (staging + raw PDFs)")]
    REDIS[("Redis (Broker, resultados, progreso y abort)")]
    WORKERS["Workers OCR xN (Celery + Poppler + Tesseract)"]

    CLI <-->|"TCP binario (uint32 + JSON/chunks)"| GW

    GW -->|"Escribe staging (.part)"| VOL
    GW -.->|"Lecturas concurrentes (?mode=ro)"| SQLITE
    GW -.->|"Progreso (SCARD)"| REDIS

    IDX -->|"Único escritor (documents + pages_fts)"| SQLITE
    IDX -->|"Mueve a raw/{id}.pdf"| VOL
    IDX <-->|"Despacha chord / lee resultados"| REDIS

    REDIS <-->|"Tareas ocr_page + consolidate_doc"| WORKERS
    VOL -.->|"Lectura de PDFs (:ro)"| WORKERS
```

## 2. Responsabilidades por componente

| Componente | Tecnología | Rol principal |
| :--- | :--- | :--- |
| **Cliente CLI** | `argparse` + `socket` | Envía `ingest` (con `--wait` opcional), `status`, `search` y `list` sobre TCP IPv4/IPv6 (1 operación por conexión). |
| **Gateway TCP** | `asyncio` + `redis.asyncio` | Atiende clientes concurrentes sin bloquear el *event loop*: recibe PDFs por *streaming* en `/data/staging` y resuelve `search`, `status` y `list` directamente contra SQLite (`?mode=ro`) y Redis. |
| **Indexer** | `multiprocessing` (`spawn`) + `SQLite WAL` | Proceso aislado y único escritor de SQLite. Valida PDFs (`pypdf`), deduplica por `(SHA-256, lang)`, despacha lotes OCR a Celery, supervisa finalización/timeout e indexa las páginas en `FTS5`. |
| **Redis** | Redis | Broker y *Result Backend* de Celery, contador idempotente de páginas completadas (`SADD`/`SCARD`) y bandera de cancelación rápida (`doc:<id>:aborted`). |
| **Workers OCR** | `Celery` + `pdf2image` + `pytesseract` | Contenedores escalables (`--scale worker=N`) con acceso de solo lectura a `/data`. Rasterizan y ejecutan OCR página por página en paralelo y devuelven el texto consolidado por Redis. |

## 3. Flujo resumido

1. **Ingesta (`INGEST`):** el cliente sube el PDF al **Gateway** en bloques de 64 KiB con handshake previo (`ready`). El **Gateway** pasa los metadatos al **Indexer** por `Pipe`; el **Indexer** valida con `pypdf`, guarda el PDF en `/data/raw/<doc_id>.pdf` y despacha un `chord` en Celery (1 tarea `ocr_page` por página + `consolidate_doc`).
2. **OCR paralelo:** los **Workers** procesan las páginas en paralelo, reportan avance en Redis (`SADD`) y devuelven el texto ordenado mediante el *Result Backend*. Ante fallo definitivo o timeout, la bandera `doc:<id>:aborted` frena las páginas restantes.
3. **Indexación y consulta:** el **Indexer** guarda el texto en `pages_fts` (SQLite FTS5) en una sola transacción y marca el documento como `INDEXED`. Mientras tanto, `SEARCH`, `STATUS` y `LIST` se responden en milisegundos directo desde el **Gateway** gracias a SQLite WAL (`?mode=ro`).
