CREATE OR REPLACE FUNCTION get_latest_predictions()
RETURNS TABLE (
    ticker                      text,
    price                       numeric,
    predicted_change_percentage numeric,
    confidence_level            numeric,
    prediction_date             timestamptz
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
