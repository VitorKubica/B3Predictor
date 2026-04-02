# DB & Cache Optimization Design

**Goal:** Eliminar round trips desnecessários ao banco, reduzir chamadas de persistência de 3×N para 3 bulk calls, e servir `GET /stocks/predictions` da RAM no hot path via cache em memória.

**Arquitetura:** Três camadas de melhoria independentes — query DB via Postgres RPC com `DISTINCT ON`, cache em memória no `BulkPredictionService`, e bulk writes na persistência. Nenhuma interface pública de API muda; apenas a camada de dados e o serviço interno são afetados.

**Tech Stack:** Python 3.11+, FastAPI lifespan, Supabase PostgREST RPC, pytest-asyncio

---

## Problemas atuais

| Problema | Localização | Impacto |
|---|---|---|
| `get_latest_predictions_per_ticker` busca todas as linhas recentes e deduplica em Python | `database/repository.py:174` | N rows desnecessários trafegam da rede |
| `get_predictions()` faz 2 DB round trips por request | `services/bulk_prediction_service.py:62-78` | Latência dobrada sem necessidade |
| `_persist_all` faz 3×N chamadas sequenciais | `services/bulk_prediction_service.py:183-201` | Batch lento para ~90 tickers = ~270 calls |
| `get_status()` chama `has_predictions_today()` a cada request | `services/bulk_prediction_service.py:50-60` | DB hit desnecessário em endpoint de status |
| `TickerClient().fetch_ibovespa_tickers()` bloqueia na 1ª requisição | `api/dependencies.py:47-52` | Primeira chamada é lenta e bloqueia event loop |

---

## Arquivo Map

| Ação | Arquivo | Responsabilidade |
|---|---|---|
| Criar | `database/migrations/001_get_latest_predictions.sql` | Função Postgres `get_latest_predictions()` com `DISTINCT ON` |
| Modificar | `database/repository.py` | `get_latest_predictions_per_ticker` via RPC; `has_predictions_today` removido; 3 novos métodos bulk |
| Modificar | `services/bulk_prediction_service.py` | Cache `_cache`/`_cache_built_at`; `get_predictions` sem DB hit; `get_status` sem DB hit; `_persist_all` bulk |
| Modificar | `api/dependencies.py` | Remover init lazy; expor `init_bulk_prediction_service(tickers)` |
| Modificar | `main.py` | Lifespan async: busca tickers no startup; inicializa `BulkPredictionService` |
| Modificar | `tests/test_bulk_prediction_service.py` | Atualizar testes para nova lógica de cache (sem `has_predictions_today`) |

---

## Seção 1 — Migration: Postgres RPC

**Arquivo:** `database/migrations/001_get_latest_predictions.sql`

```sql
CREATE OR REPLACE FUNCTION get_latest_predictions()
RETURNS TABLE (
    ticker          text,
    price           numeric,
    predicted_change_percentage numeric,
    confidence_level numeric,
    prediction_date  timestamptz
)
LANGUAGE sql
STABLE
AS $$
    SELECT DISTINCT ON (ticker)
        ticker,
        price,
        predicted_change_percentage,
        confidence_level,
        prediction_date
    FROM predictions
    ORDER BY ticker, prediction_date DESC;
$$;
```

`DISTINCT ON (ticker) ORDER BY ticker, prediction_date DESC` retorna exatamente 1 linha por ticker (a mais recente) em uma única varredura com índice em `(ticker, prediction_date)` — zero dedup em Python, zero rows extras trafegando.

A migration é aplicada via Supabase MCP (`mcp__supabase__apply_migration`) antes de qualquer alteração de código.

---

## Seção 2 — Repository

### `get_latest_predictions_per_ticker` (substitui implementação atual)

```python
def get_latest_predictions_per_ticker(self) -> list[dict]:
    if self._db is None:
        return []
    try:
        result = self._db.rpc("get_latest_predictions").execute()
        rows = result.data or []
        rows.sort(key=lambda x: x.get("confidence_level") or 0, reverse=True)
        logger.info("DB get_latest_predictions OK – %d tickers", len(rows))
        return rows
    except Exception as exc:
        logger.warning("get_latest_predictions_per_ticker failed: %s", exc)
        return []
```

### `has_predictions_today` — REMOVIDO

Essa função não é mais chamada em nenhum lugar. O frescor é determinado por `_cache_built_at` no serviço.

### Novos métodos bulk

```python
def bulk_upsert_stocks(self, tickers: list[str]) -> None:
    """Upsert múltiplos tickers em 1 call."""
    if self._db is None or not tickers:
        return
    try:
        records = [{"ticker": t} for t in tickers]
        self._db.table("stocks").upsert(records, on_conflict="ticker").execute()
        logger.info("DB bulk_upsert_stocks OK – %d tickers", len(tickers))
    except Exception as exc:
        logger.warning("bulk_upsert_stocks failed: %s", exc)


def bulk_save_training_runs(self, runs: list[dict]) -> dict[str, int]:
    """Insere N training runs em 1 call. Retorna {ticker: id}."""
    if self._db is None or not runs:
        return {}
    try:
        result = self._db.table("model_training_runs").insert(runs).execute()
        ticker_to_id = {row["ticker"]: row["id"] for row in (result.data or [])}
        logger.info("DB bulk_save_training_runs OK – %d runs", len(ticker_to_id))
        return ticker_to_id
    except Exception as exc:
        logger.warning("bulk_save_training_runs failed: %s", exc)
        return {}


def bulk_save_predictions(self, predictions: list[dict]) -> None:
    """Insere N predictions em 1 call."""
    if self._db is None or not predictions:
        return
    try:
        self._db.table("predictions").insert(predictions).execute()
        logger.info("DB bulk_save_predictions OK – %d predictions", len(predictions))
    except Exception as exc:
        logger.warning("bulk_save_predictions failed: %s", exc)
```

---

## Seção 3 — BulkPredictionService

### Estado do cache

```python
_cache: list[dict] | None = None        # rows do DB (mesmo formato de get_latest_predictions_per_ticker)
_cache_built_at: datetime | None = None # quando _cache foi populado (UTC)
```

### Lógica de frescor

```python
def _is_cache_fresh(self) -> bool:
    return (
        self._cache is not None
        and self._cache_built_at is not None
        and self._cache_built_at.date() == date.today()
    )
```

### `get_predictions()` — zero DB hit no hot path

```python
async def get_predictions(self) -> dict:
    # cache frio: não tem nada em memória
    if self._cache is None:
        logger.info("GET /stocks/predictions – cache frio, executando batch sincronamente")
        await self._run_batch()
        return self._build_response(is_stale=False)

    # cache quente e fresco (hoje)
    if self._is_cache_fresh():
        logger.info("GET /stocks/predictions – servindo %d previsões do cache", len(self._cache))
        return self._build_response(is_stale=False)

    # cache presente mas stale: serve imediatamente, refresh em background
    if not self._refreshing:
        logger.info("GET /stocks/predictions – cache stale, refresh em background")
        asyncio.create_task(self._run_batch())
    return self._build_response(is_stale=True)
```

### `get_status()` — zero DB hit

```python
def get_status(self) -> dict:
    is_fresh = self._is_cache_fresh()
    return {
        "status": self._status,
        "is_fresh": is_fresh,
        "last_run_at": self._last_run_at.isoformat() if self._last_run_at else None,
        "last_run_duration_seconds": round(self._last_run_duration, 2) if self._last_run_duration is not None else None,
        "last_success_at": self._last_success_at.isoformat() if self._last_success_at else None,
        "predictions_count": self._predictions_count,
        "tickers_skipped": self._tickers_skipped,
        "last_error": self._last_error,
    }
```

### `_run_batch()` — popula cache após conclusão

Após `_compute_all()` terminar com sucesso, busca os dados do DB e armazena em `_cache`:

```python
async def _run_batch(self) -> None:
    if self._refreshing:
        return
    self._refreshing = True
    self._status = "running"
    self._last_run_at = datetime.now(timezone.utc)
    self._last_error = None
    start = time.monotonic()
    try:
        await asyncio.to_thread(self._compute_all)
        self._cache = self._repo.get_latest_predictions_per_ticker()
        self._cache_built_at = datetime.now(timezone.utc)
        self._status = "idle"
        self._last_success_at = datetime.now(timezone.utc)
    except Exception as exc:
        self._status = "failed"
        self._last_error = str(exc)
        logger.error("Batch failed: %s", exc)
        raise
    finally:
        self._last_run_duration = time.monotonic() - start
        self._refreshing = False
```

### `_persist_all()` — 3 bulk calls em vez de 3×N

```python
def _persist_all(self, results: list[dict]) -> None:
    logger.info("Persistindo %d previsões em bulk...", len(results))

    # 1. bulk upsert stocks
    raw_tickers = [item.get("_raw_ticker", item["ticker"] + ".SA") for item in results]
    self._repo.bulk_upsert_stocks(raw_tickers)

    # 2. bulk insert training runs → retorna {ticker: id}
    training_run_records = [
        {
            "ticker": item.get("_raw_ticker", item["ticker"] + ".SA"),
            "model_version": "regression_v1",
            "dataset_period": "max",
            "val_mae": item.get("_val_mae"),
        }
        for item in results
    ]
    ticker_to_run_id = self._repo.bulk_save_training_runs(training_run_records)

    # 3. bulk insert predictions
    prediction_records = [
        {
            "ticker": item.get("_raw_ticker", item["ticker"] + ".SA"),
            "model_version": "regression_v1",
            "predicted_change_percentage": item["prediction"],
            "confidence_level": item["confidence"],
            "price": item["price"],
            "training_run_id": ticker_to_run_id.get(
                item.get("_raw_ticker", item["ticker"] + ".SA")
            ),
        }
        for item in results
    ]
    self._repo.bulk_save_predictions(prediction_records)
```

### `_build_response()` — usa `_cache` diretamente

```python
def _build_response(self, *, is_stale: bool) -> dict:
    predictions = self._cache or []
    computed_at = (
        max(p["prediction_date"] for p in predictions)
        if predictions
        else datetime.now(timezone.utc).isoformat()
    )
    return {
        "computed_at": computed_at,
        "is_stale": is_stale,
        "predictions": [
            {
                "ticker": p["ticker"].replace(".SA", ""),
                "price": float(p.get("price") or 0),
                "prediction": float(p.get("predicted_change_percentage") or 0),
                "confidence": float(p.get("confidence_level") or 0),
            }
            for p in predictions
        ],
    }
```

---

## Seção 4 — Startup async (`main.py` + `dependencies.py`)

### `api/dependencies.py`

Remover o init lazy do `BulkPredictionService` e expor uma função de inicialização:

```python
_bulk_prediction_service: BulkPredictionService | None = None


def init_bulk_prediction_service(tickers: list[str]) -> None:
    global _bulk_prediction_service
    _bulk_prediction_service = BulkPredictionService(
        stock_client=_stock_client,
        tickers=tickers,
        repository=_repository,
    )


def get_bulk_prediction_service() -> BulkPredictionService:
    if _bulk_prediction_service is None:
        raise RuntimeError("BulkPredictionService not initialized — startup did not complete")
    return _bulk_prediction_service
```

### `main.py`

```python
from contextlib import asynccontextmanager
import asyncio
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from api.routes import predictions, stocks, news, stock_predictions
from api.dependencies import init_bulk_prediction_service
from integrations.ticker_client import TickerClient


@asynccontextmanager
async def lifespan(app: FastAPI):
    tickers = await asyncio.to_thread(TickerClient().fetch_ibovespa_tickers)
    init_bulk_prediction_service(tickers)
    yield


app = FastAPI(
    title="Stock Market Prediction API",
    description="Predicts stock trends using technical indicators and news sentiment analysis.",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(stock_predictions.router)
app.include_router(predictions.router)
app.include_router(stocks.router)
app.include_router(news.router)


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError) -> JSONResponse:
    return JSONResponse(status_code=404, content={"detail": str(exc)})
```

---

## Seção 5 — Testes atualizados

Os testes existentes em `tests/test_bulk_prediction_service.py` dependem de `repo.has_predictions_today` e do construtor `_make_service(has_today=True/False)`. Com o novo design, frescor vem de `_cache_built_at`.

### Novo helper `_make_service`

```python
def _make_service(tickers=None, cache=None, cache_built_at=None):
    repo = MagicMock()
    repo.get_latest_predictions_per_ticker.return_value = (
        cache if cache is not None else _sample_db_predictions()
    )
    repo.bulk_upsert_stocks.return_value = None
    repo.bulk_save_training_runs.return_value = {"PETR4.SA": 1, "VALE3.SA": 2}
    repo.bulk_save_predictions.return_value = None

    service = BulkPredictionService(
        stock_client=MagicMock(),
        tickers=tickers or ["PETR4.SA", "VALE3.SA"],
        repository=repo,
    )
    if cache is not None:
        service._cache = cache
    if cache_built_at is not None:
        service._cache_built_at = cache_built_at
    return service
```

### Casos de teste a atualizar/adicionar

- `test_cold_cache_computes_and_returns` — `service._cache is None` → batch roda
- `test_fresh_data_returns_without_computing` — `_cache_built_at = datetime.now(UTC)` (hoje) → batch não roda
- `test_stale_data_returns_stale_true` — `_cache_built_at = ontem` → `is_stale=True`, `create_task` chamado
- `test_response_sorted_by_confidence_desc` — mesmo comportamento
- `test_failed_ticker_is_skipped` — mesmo comportamento
- `test_all_tickers_fail_raises` — mesmo comportamento
- `test_response_has_computed_at_iso_format` — mesmo comportamento
- `test_get_status_is_fresh_true` — `_cache_built_at = hoje` → `is_fresh=True`, zero DB calls
- `test_get_status_is_fresh_false` — `_cache_built_at = ontem` → `is_fresh=False`, zero DB calls

---

## Spec Self-Review

**Placeholder scan:** nenhum TBD, TODO ou seção incompleta encontrada.

**Consistência interna:**
- `_cache` armazena `list[dict]` (rows do DB) — `_build_response` itera sobre `_cache` ✓
- `_is_cache_fresh` usa `_cache_built_at.date() == date.today()` — importar `date` de `datetime` ✓
- `bulk_save_training_runs` retorna `{ticker: str → id: int}` — `_persist_all` usa `ticker_to_run_id.get(raw_ticker)` ✓
- `get_bulk_prediction_service()` levanta `RuntimeError` se não inicializado — lifespan garante init antes de qualquer request ✓

**Scope:** foco exclusivo em performance de DB e cache; nenhuma interface pública alterada.
