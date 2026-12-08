# OCRPDF — Sistema Distribuido de Ingesta OCR y Búsqueda en PDFs

Trabajo Final Integrador de **Computación II (Cód. 2038)** — Ingeniería en Informática, Universidad de Mendoza.  
**Alumno:** Tadeo Drube Perez (Legajo 62222)

## Descripción

**OCRPDF** es una aplicación cliente-servidor distribuida que desacopla la recepción de documentos PDF escaneados, el reconocimiento óptico de caracteres (**OCR** paralelo por página) y la indexación/búsqueda de texto completo (*Full-Text Search*):

- **Gateway TCP Asíncrono (`asyncio`):** servidor dual-stack IPv4/IPv6 con protocolo binario propio (*length-prefixed framing*) que multiplexa subidas concurrentes por *streaming* y consultas rápidas sin bloquear el *event loop*.
- **Coordinador e Indexador (`multiprocessing` + SQLite FTS5 WAL):** proceso local comunicado por IPC que valida PDFs (`pypdf` + deduplicación `SHA-256`), coordina lotes de OCR y mantiene el índice invertido `BM25` en modo WAL.
- **Workers Distribuidos (`Celery` + `Redis` + `Poppler` + `Tesseract`):** contenedores escalables horizontalmente que rasterizan y ejecutan OCR página por página en paralelo con seguimiento atómico e idempotente de progreso.

## Documentación

- [`doc/ARQUITECTURA.md`](./doc/ARQUITECTURA.md): diagrama de arquitectura, procesos, mecanismos de IPC y responsabilidades de cada componente.

## Uso previsto del Cliente CLI

```bash
# Ingestar un PDF para OCR (español o inglés) y esperar opcionalmente el progreso en vivo
python3 -m client.cli ingest documento.pdf --lang spa --wait

# Consultar estado y avance de páginas (hechas/total)
python3 -m client.cli status 1

# Buscar términos o frases exactas con ranking BM25 y fragmentos resaltados
python3 -m client.cli search "programacion concurrente" --limit 10

# Listar documentos registrados
python3 -m client.cli list --status INDEXED
```
