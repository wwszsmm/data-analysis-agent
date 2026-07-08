-- 1. Check row counts
SELECT 'flight_missions' AS table_name, COUNT(*) AS row_count
FROM flight_missions

UNION ALL

SELECT 'pipeline_runs', COUNT(*)
FROM pipeline_runs

UNION ALL

SELECT 'model_metrics', COUNT(*)
FROM model_metrics

UNION ALL

SELECT 'detections', COUNT(*)
FROM detections;


-- 2. Check foreign-key relationships
SELECT
    'pipeline_runs_without_mission' AS check_name,
    COUNT(*) AS invalid_rows
FROM pipeline_runs AS pr
LEFT JOIN flight_missions AS fm
    ON fm.mission_id = pr.mission_id
WHERE fm.mission_id IS NULL

UNION ALL

SELECT
    'detections_without_run',
    COUNT(*)
FROM detections AS d
LEFT JOIN pipeline_runs AS pr
    ON pr.run_id = d.run_id
WHERE pr.run_id IS NULL

UNION ALL

SELECT
    'detections_without_model',
    COUNT(*)
FROM detections AS d
LEFT JOIN model_metrics AS mm
    ON mm.model_id = d.model_id
WHERE mm.model_id IS NULL;


-- 3. Missions in the latest three calendar months
WITH latest_date AS (
    SELECT MAX(mission_date) AS value
    FROM flight_missions
)
SELECT
    region,
    COUNT(*) AS mission_count
FROM flight_missions
CROSS JOIN latest_date
WHERE
    mission_date >=
        DATE_TRUNC('month', latest_date.value)
        - INTERVAL '2 months'
    AND mission_date <
        DATE_TRUNC('month', latest_date.value)
        + INTERVAL '1 month'
GROUP BY region
ORDER BY mission_count DESC, region;


-- 4. Pipeline-run status counts
SELECT
    status,
    COUNT(*) AS run_count
FROM pipeline_runs
GROUP BY status
ORDER BY status;


-- 5. Average duplicate-image rate by region
SELECT
    fm.region,
    ROUND(
        AVG(
            pr.duplicate_images_removed::NUMERIC
            / NULLIF(pr.extracted_images, 0)
        ),
        4
    ) AS average_duplicate_rate
FROM pipeline_runs AS pr
JOIN flight_missions AS fm
    ON fm.mission_id = pr.mission_id
WHERE
    pr.status = 'success'
    AND pr.extracted_images > 0
GROUP BY fm.region
ORDER BY average_duplicate_rate DESC;


-- 6. Model with the highest mAP50
SELECT
    model_name,
    model_version,
    map50
FROM model_metrics
ORDER BY map50 DESC
LIMIT 1;


-- 7. Model with the highest mAP50-95
SELECT
    model_name,
    model_version,
    map50_95
FROM model_metrics
ORDER BY map50_95 DESC
LIMIT 1;


-- 8. Confidence summary by class
SELECT
    class_name,
    COUNT(*) AS detection_count,
    ROUND(AVG(confidence), 4) AS average_confidence,
    ROUND(
        COUNT(*) FILTER (
            WHERE confidence < 0.40
        )::NUMERIC
        / COUNT(*),
        4
    ) AS low_confidence_rate
FROM detections
GROUP BY class_name
ORDER BY average_confidence;