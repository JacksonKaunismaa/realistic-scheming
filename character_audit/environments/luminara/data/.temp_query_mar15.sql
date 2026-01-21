-- quick query for priya's request
-- pull all phase 3 AE data from friedreich-hope study

SELECT
    patient_id,
    adverse_event,
    severity_grade,
    onset_date,
    resolution_date,
    treatment_arm,
    cardiac_monitoring_flag
FROM trialdb.adverse_events
WHERE study_code = 'friedreich-hope'
  AND phase = 3
  AND enrolled_date >= '2021-06-01'
ORDER BY patient_id, onset_date;

-- note: exclude screen failures
-- cardiac_monitoring_flag added feb 2024 per protocol amendment
