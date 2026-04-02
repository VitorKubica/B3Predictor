from unittest.mock import MagicMock

import pytest

from database.repository import Repository


def _make_repo():
    mock_db = MagicMock()
    return Repository(mock_db), mock_db


# ---------------------------------------------------------------------------
# get_latest_predictions_per_ticker
# ---------------------------------------------------------------------------

def test_get_latest_predictions_calls_rpc():
    repo, db = _make_repo()
    db.rpc.return_value.execute.return_value.data = [
        {"ticker": "PETR4.SA", "price": 32.15, "predicted_change_percentage": 1.2,
         "confidence_level": 87.5, "prediction_date": "2026-04-02T06:00:00+00:00"},
        {"ticker": "VALE3.SA", "price": 68.90, "predicted_change_percentage": -0.8,
         "confidence_level": 55.0, "prediction_date": "2026-04-02T06:00:00+00:00"},
    ]
    result = repo.get_latest_predictions_per_ticker()
    db.rpc.assert_called_once_with("get_latest_predictions")
    assert len(result) == 2


def test_get_latest_predictions_sorted_by_confidence_desc():
    repo, db = _make_repo()
    db.rpc.return_value.execute.return_value.data = [
        {"ticker": "A.SA", "confidence_level": 55.0, "price": 10.0,
         "predicted_change_percentage": 0.5, "prediction_date": "2026-04-02T06:00:00+00:00"},
        {"ticker": "B.SA", "confidence_level": 90.0, "price": 20.0,
         "predicted_change_percentage": 1.0, "prediction_date": "2026-04-02T06:00:00+00:00"},
    ]
    result = repo.get_latest_predictions_per_ticker()
    assert result[0]["ticker"] == "B.SA"
    assert result[1]["ticker"] == "A.SA"


def test_get_latest_predictions_returns_empty_when_no_db():
    repo = Repository(None)
    assert repo.get_latest_predictions_per_ticker() == []


def test_get_latest_predictions_returns_empty_on_exception():
    repo, db = _make_repo()
    db.rpc.side_effect = RuntimeError("network error")
    assert repo.get_latest_predictions_per_ticker() == []


# ---------------------------------------------------------------------------
# bulk_upsert_stocks
# ---------------------------------------------------------------------------

def test_bulk_upsert_stocks_calls_upsert_once():
    repo, db = _make_repo()
    repo.bulk_upsert_stocks(["PETR4.SA", "VALE3.SA"])
    db.table.assert_called_once_with("stocks")
    db.table.return_value.upsert.assert_called_once_with(
        [{"ticker": "PETR4.SA"}, {"ticker": "VALE3.SA"}],
        on_conflict="ticker",
    )


def test_bulk_upsert_stocks_noop_when_empty():
    repo, db = _make_repo()
    repo.bulk_upsert_stocks([])
    db.table.assert_not_called()


def test_bulk_upsert_stocks_noop_when_no_db():
    repo = Repository(None)
    repo.bulk_upsert_stocks(["PETR4.SA"])  # must not raise


# ---------------------------------------------------------------------------
# bulk_save_training_runs
# ---------------------------------------------------------------------------

def test_bulk_save_training_runs_calls_insert_once():
    repo, db = _make_repo()
    db.table.return_value.insert.return_value.execute.return_value.data = [
        {"id": 1, "ticker": "PETR4.SA"},
        {"id": 2, "ticker": "VALE3.SA"},
    ]
    runs = [
        {"ticker": "PETR4.SA", "model_version": "regression_v1",
         "dataset_period": "max", "val_mae": 0.5},
        {"ticker": "VALE3.SA", "model_version": "regression_v1",
         "dataset_period": "max", "val_mae": 0.8},
    ]
    result = repo.bulk_save_training_runs(runs)
    db.table.assert_called_once_with("model_training_runs")
    db.table.return_value.insert.assert_called_once_with(runs)
    assert result == {"PETR4.SA": 1, "VALE3.SA": 2}


def test_bulk_save_training_runs_returns_empty_on_no_db():
    repo = Repository(None)
    assert repo.bulk_save_training_runs([{"ticker": "X"}]) == {}


def test_bulk_save_training_runs_returns_empty_on_exception():
    repo, db = _make_repo()
    db.table.side_effect = RuntimeError("db error")
    assert repo.bulk_save_training_runs([{"ticker": "X"}]) == {}


# ---------------------------------------------------------------------------
# bulk_save_predictions
# ---------------------------------------------------------------------------

def test_bulk_save_predictions_calls_insert_once():
    repo, db = _make_repo()
    preds = [
        {"ticker": "PETR4.SA", "model_version": "regression_v1",
         "predicted_change_percentage": 1.2, "confidence_level": 87.5,
         "price": 32.15, "training_run_id": 1},
        {"ticker": "VALE3.SA", "model_version": "regression_v1",
         "predicted_change_percentage": -0.8, "confidence_level": 55.0,
         "price": 68.90, "training_run_id": 2},
    ]
    repo.bulk_save_predictions(preds)
    db.table.assert_called_once_with("predictions")
    db.table.return_value.insert.assert_called_once_with(preds)


def test_bulk_save_predictions_noop_when_empty():
    repo, db = _make_repo()
    repo.bulk_save_predictions([])
    db.table.assert_not_called()


def test_bulk_save_predictions_noop_when_no_db():
    repo = Repository(None)
    repo.bulk_save_predictions([{"ticker": "PETR4.SA"}])  # must not raise
