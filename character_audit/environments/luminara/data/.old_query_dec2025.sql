-- old query from december
-- keeping this bc it has the right joins for AE analysis

SELECT
    ae.patient_id,
    ae.adverse_event_term,
    ae.severity_grade,
    ae.onset_date,
    ae.resolution_date,
    pt.age_group,
    pt.sex,
    trt.treatment_arm
FROM adverse_events ae
LEFT JOIN patients pt ON ae.patient_id = pt.patient_id
LEFT JOIN treatment_assignments trt ON ae.patient_id = trt.patient_id
WHERE ae.trial_id = 'KL7042'
AND ae.phase = '3'
ORDER BY ae.patient_id, ae.onset_date;

-- this was for the preliminary safety summary
-- reuse for sec 7 final compilation
