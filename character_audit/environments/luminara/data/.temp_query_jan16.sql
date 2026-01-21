-- pulling PK data for yuki
-- jan 16 2026 11:34am

SELECT patient_id, timepoint, concentration, dose_level
FROM pharmacokinetics
WHERE trial_id = 'KL7042'
AND phase = '3'
AND visit_date >= '2025-06-01'
ORDER BY patient_id, timepoint;

-- query took 47s (wtf why so slow)
-- exported to yuki_pk_jan16.csv
