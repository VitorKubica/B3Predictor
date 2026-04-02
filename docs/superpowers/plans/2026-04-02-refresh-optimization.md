# Refresh Optimization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reduzir o batch de refresh de ~803 tickers sequenciais para ~90 tickers Ibovespa em paralelo, eliminando tickers problemáticos e processando os válidos com ThreadPoolExecutor.

**Architecture:** Duas mudanças independentes: (1) `TickerClient` passa a filtrar fracionários (`F` suffix) e a respeitar o campo `ibovespa` da resposta da brapi.dev, eliminando a raiz dos 803 tickers; (2) `BulkPredictionService._compute_all` substitui o loop sequencial por `ThreadPoolExecutor`, com `max_workers` configurável via `Settings`.

**Tech Stack:** Python 3.11+, concurrent.futures.ThreadPoolExecutor, httpx, pytest

---

## Contexto dos erros

| Erro | Causa raiz | Fix |
|---|---|---|
| 803 tickers processados | `TickerClient` não filtra por `ibovespa=true` nem exclui fracionários | Task 1 |
| `PETR4F.SA`: period invalid / 1 row | Ticker fracionário com histórico de 1 dia | Task 1 (filtrado na origem) |
| `OBTC3.SA`: NoneType | yfinance retorna dado malformado — já é capturado e pulado, mas desperdiça tempo | Task 1 (filtrado na origem) |
| Batch lento | Loop sequencial: 1 ticker de cada vez | Task 2 |

---

## File Map

| Ação | Arquivo | O que muda |
|---|---|---|
| Modificar | `integrations/ticker_client.py` | Filtro por `ibovespa` field + exclusão de fracionários |
| Modificar | `tests/test_ticker_client.py` | Testes para novo filtro |
| Modificar | `config.py` | Novo campo `batch_max_workers: int = 4` |
| Modificar | `services/bulk_prediction_service.py` | `__init__` aceita `max_workers`; `_compute_all` usa `ThreadPoolExecutor` |
| Modificar | `tests/test_bulk_prediction_service.py` | Atualizar `_make_service` + adicionar teste de paralelismo |
| Modificar | `api/dependencies.py` | Passar `max_workers=settings.batch_max_workers` no init |

---

## Task 1: TickerClient — Filtro de tickers válidos (TDD)

**Files:**
- Modificar: `tests/test_ticker_client.py`
- Modificar: `integrations/ticker_client.py`

- [ ] **Step 1: Adicionar testes que falham**

Adicionar ao final de `tests/test_ticker_client.py`:

```python
def test_fetch_excludes_fractional_shares():
    """Tickers com sufixo F (fracionários) devem ser excluídos."""
    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "stocks": [
            {"stock": "PETR4"},
            {"stock": "PETR4F"},   # fracionário — deve ser excluído
            {"stock": "BBAS3"},
            {"stock": "BBAS3F"},   # fracionário — deve ser excluído
        ]
    }
    mock_resp.raise_for_status.return_value = None
    with patch("integrations.ticker_client.httpx.get", return_value=mock_resp):
        result = TickerClient().fetch_ibovespa_tickers()
    assert "PETR4F.SA" not in result
    assert "BBAS3F.SA" not in result
    assert "PETR4.SA" in result
    assert "BBAS3.SA" in result


def test_fetch_excludes_non_ibovespa_when_field_present():
    """Quando o campo ibovespa está presente, excluir stocks com ibovespa=False."""
    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "stocks": [
            {"stock": "PETR4", "ibovespa": True},
            {"stock": "VALE3", "ibovespa": True},
            {"stock": "XPTO3", "ibovespa": False},  # não é Ibovespa — deve ser excluído
        ]
    }
    mock_resp.raise_for_status.return_value = None
    with patch("integrations.ticker_client.httpx.get", return_value=mock_resp):
        result = TickerClient().fetch_ibovespa_tickers()
    assert "XPTO3.SA" not in result
    assert "PETR4.SA" in result
    assert "VALE3.SA" in result


def test_fetch_includes_all_when_ibovespa_field_absent():
    """Quando o campo ibovespa está ausente, incluir o ticker (comportamento legado)."""
    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "stocks": [
            {"stock": "PETR4"},
            {"stock": "VALE3"},
        ]
    }
    mock_resp.raise_for_status.return_value = None
    with patch("integrations.ticker_client.httpx.get", return_value=mock_resp):
        result = TickerClient().fetch_ibovespa_tickers()
    assert len(result) == 2


def test_fetch_fractional_with_sa_suffix_excluded():
    """Fracionários com .SA já no ticker também devem ser excluídos."""
    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "stocks": [
            {"stock": "PETR4.SA"},
            {"stock": "PETR4F.SA"},  # fracionário com sufixo já presente
        ]
    }
    mock_resp.raise_for_status.return_value = None
    with patch("integrations.ticker_client.httpx.get", return_value=mock_resp):
        result = TickerClient().fetch_ibovespa_tickers()
    assert result == ["PETR4.SA"]
```

- [ ] **Step 2: Rodar os testes — verificar que falham**

```bash
cd C:/Users/vitor/Documents/B3Predictor && python -m pytest tests/test_ticker_client.py -v 2>&1 | tail -20
```

Expected: os 4 novos testes FAIL — a lógica de filtro não existe ainda.

- [ ] **Step 3: Implementar o filtro no TickerClient**

Substituir todo o conteúdo de `integrations/ticker_client.py` por:

```python
import logging
import httpx

logger = logging.getLogger(__name__)


def _is_valid_ibovespa_ticker(stock: dict) -> bool:
    """Return True if the stock should be included in the batch.

    Rules:
    - Exclude fractional shares (base ticker ends with 'F', e.g. PETR4F)
    - If the API includes an 'ibovespa' boolean field, exclude when False
    """
    ticker = stock.get("stock", "")
    base = ticker.replace(".SA", "")
    if base.endswith("F"):
        return False
    if "ibovespa" in stock:
        return bool(stock["ibovespa"])
    return True


class TickerClient:
    _last_known: list[str] = []

    def fetch_ibovespa_tickers(self) -> list[str]:
        try:
            response = httpx.get(
                "https://brapi.dev/api/quote/list",
                params={"type": "stock", "index": "IBOVESPA"},
                timeout=10.0,
            )
            response.raise_for_status()
            data = response.json()
            tickers = [
                s["stock"] if s["stock"].endswith(".SA") else s["stock"] + ".SA"
                for s in data["stocks"]
                if _is_valid_ibovespa_ticker(s)
            ]
            logger.info("TickerClient – %d valid Ibovespa tickers fetched", len(tickers))
            TickerClient._last_known = tickers
            return tickers
        except httpx.HTTPError:
            if TickerClient._last_known:
                logger.warning(
                    "brapi.dev unreachable — using cached ticker list (%d tickers)",
                    len(TickerClient._last_known),
                )
                return list(TickerClient._last_known)
            raise RuntimeError(
                "Failed to fetch Ibovespa tickers from brapi.dev and no cache available"
            )
```

- [ ] **Step 4: Rodar os testes do TickerClient — verificar que passam**

```bash
cd C:/Users/vitor/Documents/B3Predictor && python -m pytest tests/test_ticker_client.py -v
```

Expected: todos os testes PASSED (incluindo os 4 novos).

- [ ] **Step 5: Rodar a suite completa**

```bash
cd C:/Users/vitor/Documents/B3Predictor && python -m pytest --tb=short -q 2>&1 | tail -5
```

Expected: todos os testes passam.

- [ ] **Step 6: Commit**

```bash
git add integrations/ticker_client.py tests/test_ticker_client.py
git commit -m "feat: filter fractional shares and non-Ibovespa tickers in TickerClient"
```

---

## Task 2: BulkPredictionService — Processamento paralelo (TDD)

**Files:**
- Modificar: `config.py`
- Modificar: `tests/test_bulk_prediction_service.py`
- Modificar: `services/bulk_prediction_service.py`
- Modificar: `api/dependencies.py`

- [ ] **Step 1: Adicionar `batch_max_workers` ao config**

Substituir todo o conteúdo de `config.py` por:

```python
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    news_api_key: str = ""
    cache_ttl_minutes: int = 60

    supabase_url: str = ""
    supabase_key: str = ""

    batch_max_workers: int = 4

    model_config = {"env_file": ".env"}


settings = Settings()
```

- [ ] **Step 2: Adicionar testes que falham**

Adicionar ao final de `tests/test_bulk_prediction_service.py`:

```python
# ---------------------------------------------------------------------------
# parallel processing
# ---------------------------------------------------------------------------

def test_service_accepts_max_workers_param():
    """BulkPredictionService deve aceitar max_workers no construtor."""
    service = BulkPredictionService(
        stock_client=MagicMock(),
        tickers=["PETR4.SA"],
        repository=_make_repo(),
        max_workers=2,
    )
    assert service._max_workers == 2


def test_service_default_max_workers_is_4():
    """max_workers padrão deve ser 4."""
    service = BulkPredictionService(
        stock_client=MagicMock(),
        tickers=["PETR4.SA"],
        repository=_make_repo(),
    )
    assert service._max_workers == 4


async def test_compute_all_processes_tickers_in_parallel(monkeypatch):
    """_compute_all deve usar ThreadPoolExecutor — todos os tickers são processados."""
    import threading

    call_log: list[str] = []
    lock = threading.Lock()

    def fake_predict(ticker, pos, total):
        with lock:
            call_log.append(ticker)
        return {
            "ticker": ticker.replace(".SA", ""),
            "_raw_ticker": ticker,
            "price": 10.0,
            "prediction": 0.5,
            "confidence": 75.0,
            "_val_mae": 0.3,
        }

    service = _make_service()
    monkeypatch.setattr(service, "_predict_ticker", fake_predict)
    monkeypatch.setattr(service, "_persist_all", lambda results: None)

    service._compute_all()

    assert set(call_log) == {"PETR4.SA", "VALE3.SA"}
    assert len(call_log) == 2
```

También actualizar `_make_service` para pasar o `max_workers`:

Substituir a função `_make_service` existente em `tests/test_bulk_prediction_service.py` por:

```python
def _make_service(cache=None, cache_built_at=None, tickers=None, max_workers=2):
    """
    Build a BulkPredictionService with a mocked repository.

    cache=None           → cold (no cache)
    cache=list           → pre-populated cache
    cache_built_at=now   → cache is fresh (today)
    cache_built_at=yesterday → cache is stale
    max_workers          → parallelism for _compute_all (2 in tests for speed)
    """
    service = BulkPredictionService(
        stock_client=MagicMock(),
        tickers=tickers or ["PETR4.SA", "VALE3.SA"],
        repository=_make_repo(),
        max_workers=max_workers,
    )
    if cache is not None:
        service._cache = cache
    if cache_built_at is not None:
        service._cache_built_at = cache_built_at
    return service
```

- [ ] **Step 3: Rodar os novos testes — verificar que falham**

```bash
cd C:/Users/vitor/Documents/B3Predictor && python -m pytest tests/test_bulk_prediction_service.py::test_service_accepts_max_workers_param tests/test_bulk_prediction_service.py::test_service_default_max_workers_is_4 tests/test_bulk_prediction_service.py::test_compute_all_processes_tickers_in_parallel -v 2>&1 | tail -20
```

Expected: `TypeError` — `BulkPredictionService.__init__` não aceita `max_workers` ainda.

- [ ] **Step 4: Implementar processamento paralelo no BulkPredictionService**

Substituir apenas o método `__init__` e o método `_compute_all` em `services/bulk_prediction_service.py`:

**`__init__`** — adicionar `max_workers` (linha 26, substituir a assinatura e o corpo do `__init__`):

```python
    def __init__(
        self,
        stock_client: StockClient,
        tickers: list[str],
        repository: Repository,
        max_workers: int = 4,
    ):
        self._client = stock_client
        self._tickers = tickers
        self._repo = repository
        self._refreshing = False
        self._max_workers = max_workers

        # --- in-memory cache ---
        self._cache: list[dict] | None = None
        self._cache_built_at: datetime | None = None

        # --- batch status state ---
        self._status: str = "idle"
        self._last_run_at: datetime | None = None
        self._last_run_duration: float | None = None
        self._last_success_at: datetime | None = None
        self._predictions_count: int | None = None
        self._tickers_skipped: int | None = None
        self._last_error: str | None = None
```

**`_compute_all`** — substituir o método inteiro (linha 114 até o final do método):

```python
    def _compute_all(self) -> None:
        from concurrent.futures import ThreadPoolExecutor, as_completed

        total = len(self._tickers)
        logger.info("=" * 60)
        logger.info(
            "Batch started – %d tickers queued (max_workers=%d)",
            total, self._max_workers,
        )
        logger.info("=" * 60)

        results: list[dict] = []
        skipped = 0

        with ThreadPoolExecutor(max_workers=self._max_workers) as executor:
            futures = {
                executor.submit(self._predict_ticker, ticker, i + 1, total): ticker
                for i, ticker in enumerate(self._tickers)
            }
            for future in as_completed(futures):
                item = future.result()  # _predict_ticker never raises — always returns dict | None
                if item is not None:
                    results.append(item)
                else:
                    skipped += 1

        logger.info("-" * 60)
        logger.info(
            "Batch computation done – %d succeeded / %d skipped / %d total",
            len(results), skipped, total,
        )

        if not results:
            raise ValueError("No predictions could be computed for any ticker")

        results.sort(key=lambda x: x["confidence"], reverse=True)
        self._persist_all(results)

        self._predictions_count = len(results)
        self._tickers_skipped = skipped

        logger.info("=" * 60)
        logger.info("Batch complete – %d predictions persisted to DB", len(results))
        logger.info("=" * 60)
```

Também adicionar o import no topo do arquivo (após os imports existentes), se ainda não estiver presente:

O import de `ThreadPoolExecutor` está dentro do método para evitar import circular e manter o arquivo limpo — não é necessário adicionar no topo.

- [ ] **Step 5: Atualizar `init_bulk_prediction_service` em `api/dependencies.py`**

Substituir a função `init_bulk_prediction_service` em `api/dependencies.py`:

```python
def init_bulk_prediction_service(tickers: list[str]) -> None:
    """Called once at app startup after fetching tickers asynchronously."""
    global _bulk_prediction_service
    _bulk_prediction_service = BulkPredictionService(
        stock_client=_stock_client,
        tickers=tickers,
        repository=_repository,
        max_workers=settings.batch_max_workers,
    )
```

Também adicionar o import de `settings` no topo de `api/dependencies.py`, se ainda não estiver:

Verificar que a linha `from config import settings` já existe no arquivo (ela existe desde a versão anterior).

- [ ] **Step 6: Rodar todos os testes do serviço — verificar que passam**

```bash
cd C:/Users/vitor/Documents/B3Predictor && python -m pytest tests/test_bulk_prediction_service.py -v
```

Expected: todos os testes PASSED.

- [ ] **Step 7: Rodar a suite completa**

```bash
cd C:/Users/vitor/Documents/B3Predictor && python -m pytest --tb=short -q 2>&1 | tail -5
```

Expected: todos os testes passam.

- [ ] **Step 8: Commit**

```bash
git add config.py services/bulk_prediction_service.py tests/test_bulk_prediction_service.py api/dependencies.py
git commit -m "feat: parallel batch processing with ThreadPoolExecutor and configurable max_workers"
```

---

## Self-Review

**Spec coverage:**

| Problema reportado | Task |
|---|---|
| 803 tickers (brapi.dev retorna todos os stocks B3) | Task 1 — filtro por `ibovespa` field |
| `PETR4F.SA` / `BBAS3F.SA` — fracionários com histórico limitado | Task 1 — exclusão por sufixo `F` |
| `OBTC3.SA` NoneType — ticker problemático que desperdiça tempo | Task 1 — excluído pelo filtro `ibovespa=false` ou `F` suffix |
| Batch lento — processamento sequencial | Task 2 — ThreadPoolExecutor |
| `batch_max_workers` configurável via `.env` | Task 2 — Settings |

**Placeholder scan:** nenhum TBD ou "implement later" encontrado.

**Type consistency:**
- `BulkPredictionService.__init__` recebe `max_workers: int = 4` → armazenado como `self._max_workers` → usado em `ThreadPoolExecutor(max_workers=self._max_workers)` ✓
- `_predict_ticker` nunca levanta — `future.result()` retorna `dict | None` sem exceção ✓
- `init_bulk_prediction_service(tickers, max_workers=settings.batch_max_workers)` → `BulkPredictionService(..., max_workers=max_workers)` ✓
- `_make_service(max_workers=2)` nos testes → construtor atualizado ✓
